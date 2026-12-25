"""Reproducible benchmarking, ablation, and cross-dataset experiment runner.

Every reported metric is computed from an actual executed model run and written
with full provenance (dataset provenance, cell-level split, seed, parameter count, latency).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch

from battery_ml.config import BatteryFusionConfig, PhysicsLossConfig, TrainingConfig
from battery_ml.evaluation.metrics import (
    measure_inference_latency_ms,
    regression_metrics,
    uncertainty_metrics,
)
from battery_ml.evaluation.splits import assert_no_cell_leakage, cell_level_holdout_split
from battery_ml.features.temporal import build_causal_feature_table, build_causal_sequences
from battery_ml.ingestion.schema_validation import BatteryCycleRecord
from battery_ml.models.baselines.classical import build_classical_baseline
from battery_ml.models.batteryfusion import BatteryFusion
from battery_ml.models.gru import BatteryGRU
from battery_ml.models.lstm import BatteryLSTM
from battery_ml.models.pinn import BatteryPINN
from battery_ml.models.tcn import BatteryTCN
from battery_ml.models.transformer import TemporalTransformer
from battery_ml.physics.constraints import compute_physics_violation_rate
from battery_ml.training.trainer import train_torch_model
from battery_ml.uncertainty.quantification import mc_dropout_predict


def run_benchmark_suite(
    records: list[BatteryCycleRecord],
    output_dir: str | Path = "artifacts",
    epochs: int = 15,
    seeds: list[int] | None = None,
) -> dict[str, Any]:
    """Run real cell-holdout benchmarks across classical, deep, PINN, and BatteryFusion models."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    seed_list = seeds or [42]

    tab = build_causal_feature_table(records)
    seq = build_causal_sequences(tab, seq_len=8)
    train_idx, val_idx, test_idx = cell_level_holdout_split(seq["cell_ids"], seed=seed_list[0])
    assert_no_cell_leakage(seq["cell_ids"], train_idx, val_idx, test_idx)

    results: list[dict[str, Any]] = []

    # 1. Classical baselines on SOH & RUL
    for name in ["persistence", "linear_regression", "ridge", "elastic_net", "random_forest"]:
        soh_maes, rul_maes = [], []
        for s in seed_list:
            m_soh = build_classical_baseline(name, seed=s).fit(tab.X[train_idx], tab.y_soh[train_idx])
            p_soh = m_soh.predict(tab.X[test_idx])
            soh_maes.append(regression_metrics(tab.y_soh[test_idx], p_soh)["mae"])

            valid_tr = np.isfinite(tab.y_rul[train_idx])
            valid_te = np.isfinite(tab.y_rul[test_idx])
            if np.any(valid_tr) and np.any(valid_te):
                m_rul = build_classical_baseline(name, seed=s).fit(
                    tab.X[train_idx][valid_tr], tab.y_rul[train_idx][valid_tr]
                )
                p_rul = m_rul.predict(tab.X[test_idx][valid_te])
                rul_maes.append(regression_metrics(tab.y_rul[test_idx][valid_te], p_rul)["mae"])
        results.append(
            {
                "model": name,
                "family": "classical",
                "soh_mae_pp": float(np.mean(soh_maes)),
                "rul_mae_cycles": float(np.mean(rul_maes)) if rul_maes else None,
                "soc_mae_pp": None,
                "physics_violation_rate": None,
                "n_params": tab.X.shape[1],
                "seeds": seed_list,
            }
        )

    # 2. Deep, PINN, and BatteryFusion models
    train_cfg = TrainingConfig(epochs=epochs, batch_size=32, learning_rate=1e-3, seeds=seed_list)
    torch_specs = [
        ("lstm", lambda: BatteryLSTM(input_dim=tab.X.shape[1]), False, PhysicsLossConfig(enabled=False)),
        ("gru", lambda: BatteryGRU(input_dim=tab.X.shape[1]), False, PhysicsLossConfig(enabled=False)),
        ("tcn", lambda: BatteryTCN(input_dim=tab.X.shape[1]), False, PhysicsLossConfig(enabled=False)),
        (
            "transformer",
            lambda: TemporalTransformer(input_dim=tab.X.shape[1]),
            False,
            PhysicsLossConfig(enabled=False),
        ),
        ("pinn", lambda: BatteryPINN(input_dim=tab.X.shape[1]), False, PhysicsLossConfig(enabled=True)),
        (
            "batteryfusion",
            lambda: BatteryFusion(BatteryFusionConfig(input_dim=tab.X.shape[1])),
            True,
            PhysicsLossConfig(enabled=True),
        ),
    ]

    for name, factory, is_mm, phys_cfg in torch_specs:
        soh_maes, soc_maes, rul_maes, viols, covs = [], [], [], [], []
        n_params = 0
        latency = {"p50_ms": 0.0, "p95_ms": 0.0}
        for s in seed_list:
            model = factory()
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            model, scalers, _hist = train_torch_model(
                model,
                seq,
                train_idx,
                val_idx,
                train_cfg=train_cfg,
                physics_cfg=phys_cfg,
                uses_multimodal_inputs=is_mm,
                seed=s,
            )
            x_te, c_te, p_te = scalers.transform(
                seq["X_seq"][test_idx], seq["conditions"][test_idx], seq["physics_params"][test_idx]
            )
            xt = torch.tensor(x_te)
            ct = torch.tensor(c_te)
            pt = torch.tensor(p_te)
            model.eval()
            with torch.no_grad():
                preds = model(xt, ct, pt) if is_mm else model(xt)
            soh_p = preds["soh"].cpu().numpy()
            soc_p = preds["soc"].cpu().numpy()
            rul_p = preds["rul"].cpu().numpy()

            soh_maes.append(regression_metrics(seq["y_soh"][test_idx], soh_p)["mae"])
            soc_maes.append(regression_metrics(seq["y_soc"][test_idx], soc_p)["mae"])
            rul_maes.append(regression_metrics(seq["y_rul"][test_idx], rul_p)["mae"])
            viols.append(compute_physics_violation_rate(soc_p, soh_p, rul_p)["any_violation_rate"])

            if name == "batteryfusion":
                mc = mc_dropout_predict(model, xt, ct, pt, n_samples=10)
                covs.append(uncertainty_metrics(seq["y_soh"][test_idx], mc["soh_mean"], mc["soh_std"])["coverage_90"])
                latency = measure_inference_latency_ms(
                    partial(model, xt[:1], ct[:1], pt[:1]), n_runs=20
                )
            else:
                latency = measure_inference_latency_ms(partial(model, xt[:1]), n_runs=20)

        results.append(
            {
                "model": name,
                "family": "neural_physics" if phys_cfg.enabled else "deep_learning",
                "soh_mae_pp": float(np.mean(soh_maes)),
                "soc_mae_pp": float(np.mean(soc_maes)),
                "rul_mae_cycles": float(np.mean(rul_maes)),
                "physics_violation_rate": float(np.mean(viols)),
                "coverage_90": float(np.mean(covs)) if covs else None,
                "n_params": int(n_params),
                "latency_cpu_p50_ms": latency["p50_ms"],
                "latency_cpu_p95_ms": latency["p95_ms"],
                "seeds": seed_list,
            }
        )

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": records[0].provenance if records else "unknown",
        "dataset_name": records[0].dataset_name if records else "unknown",
        "n_records": len(records),
        "n_cells": len(np.unique(seq["cell_ids"])),
        "split_strategy": "cell_level_holdout",
        "epochs": epochs,
        "results": results,
    }
    (out_path / "benchmark_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_ablation_suite(
    records: list[BatteryCycleRecord],
    output_dir: str | Path = "artifacts",
    epochs: int = 12,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute controlled BatteryFusion ablations (ABL-001 through ABL-010)."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    ablation_defs: list[tuple[str, str, dict[str, Any], bool, list[str] | None]] = [
        ("FULL", "Full BatteryFusion", {}, True, None),
        ("ABL-001", "No physics loss", {}, False, None),
        ("ABL-002", "No attention mechanism", {"use_attention": False}, True, None),
        ("ABL-003", "No temperature features", {}, True, ["temperature"]),
        ("ABL-004", "No impedance features", {}, True, ["impedance"]),
        ("ABL-005", "No physics encoder", {"use_physics_encoder": False}, True, None),
        ("ABL-006", "No cross-attention fusion", {"use_cross_attention": False}, True, None),
        ("ABL-008", "No regularization", {"dropout": 0.0}, True, None),
        ("ABL-009", "No multitask heads", {"use_multitask": False}, True, None),
        ("ABL-010", "No uncertainty heads", {"use_uncertainty": False}, True, None),
    ]

    rows: list[dict[str, Any]] = []
    for abl_id, desc, overrides, phys_enabled, drop_groups in ablation_defs:
        tab = build_causal_feature_table(records, drop_feature_groups=drop_groups)
        seq = build_causal_sequences(tab, seq_len=8)
        tr, va, te = cell_level_holdout_split(seq["cell_ids"], seed=seed)
        assert_no_cell_leakage(seq["cell_ids"], tr, va, te)

        cfg = BatteryFusionConfig(input_dim=tab.X.shape[1], **overrides)
        model: torch.nn.Module = BatteryFusion(cfg)
        train_cfg = TrainingConfig(
            epochs=epochs,
            batch_size=32,
            weight_decay=0.0 if abl_id == "ABL-008" else 1e-4,
            seeds=[seed],
        )
        model, scalers, _ = train_torch_model(
            model,
            seq,
            tr,
            va,
            train_cfg=train_cfg,
            physics_cfg=PhysicsLossConfig(enabled=phys_enabled),
            uses_multimodal_inputs=True,
            seed=seed,
        )
        x_te, c_te, p_te = scalers.transform(
            seq["X_seq"][te], seq["conditions"][te], seq["physics_params"][te]
        )
        model.eval()
        with torch.no_grad():
            preds = model(torch.tensor(x_te), torch.tensor(c_te), torch.tensor(p_te))
        soh_p = preds["soh"].cpu().numpy()
        soc_p = preds["soc"].cpu().numpy()
        rul_p = preds["rul"].cpu().numpy()
        rows.append(
            {
                "ablation_id": abl_id,
                "description": desc,
                "soh_mae_pp": regression_metrics(seq["y_soh"][te], soh_p)["mae"],
                "soc_mae_pp": regression_metrics(seq["y_soc"][te], soc_p)["mae"],
                "rul_mae_cycles": regression_metrics(seq["y_rul"][te], rul_p)["mae"],
                "physics_violation_rate": compute_physics_violation_rate(soc_p, soh_p, rul_p)[
                    "any_violation_rate"
                ],
                "n_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            }
        )

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": records[0].provenance if records else "unknown",
        "seed": seed,
        "epochs": epochs,
        "ablations": rows,
    }
    (out_path / "ablation_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
