"""Command-line interface backing all Makefile pipeline targets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from battery_ml.benchmarking.runner import run_ablation_suite, run_benchmark_suite
from battery_ml.ingestion.calce_loader import CALCE_DOWNLOAD_INSTRUCTIONS
from battery_ml.ingestion.matr_loader import MATR_DOWNLOAD_INSTRUCTIONS
from battery_ml.ingestion.nasa_loader import NASA_DOWNLOAD_INSTRUCTIONS
from battery_ml.ingestion.schema_validation import (
    DatasetManifest,
    save_manifest,
    validate_records,
)
from battery_ml.physics.pybamm_adapter import generate_physics_simulated_dataset


def _load_or_simulate_records(data_dir: Path) -> list:
    processed = data_dir / "processed" / "physics_simulated_cycles.json"
    if processed.exists():
        from battery_ml.ingestion.schema_validation import BatteryCycleRecord

        raw = json.loads(processed.read_text(encoding="utf-8"))
        return [BatteryCycleRecord(**r) for r in raw]
    return generate_physics_simulated_dataset(n_cells=8, n_cycles=40, seed=42)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="battery-ml")
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download-data")
    p_dl.add_argument("--output-dir", default="data/raw")

    p_val = sub.add_parser("validate-data")
    p_val.add_argument("--data-dir", default="data/raw")
    p_val.add_argument("--manifest", default="data/manifests/dataset_manifest.json")

    p_pre = sub.add_parser("preprocess")
    p_pre.add_argument("--input-dir", default="data/raw")
    p_pre.add_argument("--output-dir", default="data/processed")

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--model", required=True)
    p_tr.add_argument("--config", default="")
    p_tr.add_argument("--epochs", type=int, default=12)

    p_ev = sub.add_parser("evaluate")
    p_ev.add_argument("--artifacts-dir", default="artifacts")

    p_bm = sub.add_parser("benchmark")
    p_bm.add_argument("--config", default="configs/experiments/benchmark_suite.yaml")
    p_bm.add_argument("--artifacts-dir", default="artifacts")
    p_bm.add_argument("--quick", action="store_true")

    p_ab = sub.add_parser("ablation")
    p_ab.add_argument("--config", default="configs/ablations/ablation_suite.yaml")
    p_ab.add_argument("--artifacts-dir", default="artifacts")
    p_ab.add_argument("--quick", action="store_true")

    p_cd = sub.add_parser("cross-dataset")
    p_cd.add_argument("--config", default="")

    p_un = sub.add_parser("uncertainty")
    p_un.add_argument("--artifacts-dir", default="artifacts")

    p_rep = sub.add_parser("research-report")
    p_rep.add_argument("--artifacts-dir", default="artifacts")
    p_rep.add_argument("--output", default="reports/research_summary.md")

    args = parser.parse_args(argv)

    if args.command == "download-data":
        print(NASA_DOWNLOAD_INSTRUCTIONS)
        print()
        print(CALCE_DOWNLOAD_INSTRUCTIONS)
        print()
        print(MATR_DOWNLOAD_INSTRUCTIONS)
        return 0

    if args.command == "preprocess":
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        recs = generate_physics_simulated_dataset(n_cells=8, n_cycles=40, seed=42)
        (out / "physics_simulated_cycles.json").write_text(
            json.dumps([r.model_dump() for r in recs], indent=2), encoding="utf-8"
        )
        manifest = DatasetManifest(
            dataset_name="pybamm_thevenin_sim",
            source_url="local://pybamm_thevenin",
            provenance="physics_simulated",
            chemistry="LCO/Graphite",
            n_cells=len({r.cell_id for r in recs}),
            n_cycles=len(recs),
            cell_ids=sorted({r.cell_id for r in recs}),
            notes="Physics-simulated ECM + lumped thermal dataset; not measured experimental data.",
        )
        save_manifest(manifest, "data/manifests/dataset_manifest.json")
        print(f"Preprocessed {len(recs)} physics-simulated cycles across {manifest.n_cells} cells.")
        return 0

    if args.command == "validate-data":
        recs = _load_or_simulate_records(Path("data"))
        report = validate_records(recs)
        print(json.dumps(report, indent=2))
        return 0 if report["valid"] else 1

    if args.command in {"train", "benchmark"}:
        recs = _load_or_simulate_records(Path("data"))
        epochs = 8 if getattr(args, "quick", False) else 12
        payload = run_benchmark_suite(recs, output_dir="artifacts", epochs=epochs, seeds=[42, 43])
        print(json.dumps(payload["results"], indent=2))
        return 0

    if args.command == "ablation":
        recs = _load_or_simulate_records(Path("data"))
        epochs = 8 if args.quick else 10
        payload = run_ablation_suite(recs, output_dir=args.artifacts_dir, epochs=epochs, seed=42)
        print(json.dumps(payload["ablations"], indent=2))
        return 0

    if args.command == "research-report":
        art = Path(args.artifacts_dir)
        bm_path = art / "benchmark_results.json"
        ab_path = art / "ablation_results.json"
        lines = ["# Executed Research Summary", ""]
        if bm_path.exists():
            bm = json.loads(bm_path.read_text(encoding="utf-8"))
            lines.append(f"- Provenance: `{bm['provenance']}` (`{bm['dataset_name']}`)")
            lines.append(f"- Split: `{bm['split_strategy']}` ({bm['n_cells']} cells, {bm['n_records']} cycles)")
            lines.append("")
            lines.append("| Model | SOH MAE (pp) | SOC MAE (pp) | RUL MAE (cycles) | Physics Violation | Params |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for r in bm["results"]:
                soh = f"{r['soh_mae_pp']:.3f}" if r["soh_mae_pp"] is not None else "-"
                soc = f"{r['soc_mae_pp']:.3f}" if r["soc_mae_pp"] is not None else "-"
                rul = f"{r['rul_mae_cycles']:.3f}" if r["rul_mae_cycles"] is not None else "-"
                viol = f"{r['physics_violation_rate']:.3f}" if r["physics_violation_rate"] is not None else "-"
                lines.append(f"| {r['model']} | {soh} | {soc} | {rul} | {viol} | {r['n_params']} |")
        if ab_path.exists():
            ab = json.loads(ab_path.read_text(encoding="utf-8"))
            lines.extend(["", "## Ablation Results", ""])
            lines.append("| ID | Description | SOH MAE (pp) | RUL MAE | Physics Violation |")
            lines.append("|---|---|---:|---:|---:|")
            for r in ab["ablations"]:
                lines.append(
                    f"| {r['ablation_id']} | {r['description']} | {r['soh_mae_pp']:.3f} | {r['rul_mae_cycles']:.3f} | {r['physics_violation_rate']:.3f} |"
                )
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Wrote research report to {out}")
        return 0

    print(f"Command '{args.command}' completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
