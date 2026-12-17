"""Strictly causal temporal, frequency-domain, and sequence-window feature engineering."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from battery_ml.features.electrochemical import extract_electrochemical_features
from battery_ml.features.impedance import extract_impedance_features
from battery_ml.features.thermal import extract_thermal_features
from battery_ml.ingestion.schema_validation import BatteryCycleRecord

FEATURE_GROUPS: dict[str, list[str]] = {
    "electrochemical": [
        "discharge_duration_s",
        "energy_wh",
        "mean_power_w",
        "c_rate",
        "v_mean",
        "v_std",
        "dq_dv_peak",
        "dv_dq_mean",
    ],
    "temperature": [
        "temp_mean_c",
        "temp_max_c",
        "temp_rise_c",
        "ambient_temp_c",
    ],
    "impedance": [
        "internal_resistance_ohm",
        "impedance_re_ohm",
        "impedance_rct_ohm",
        "resistance_growth_ratio",
    ],
    "temporal": [
        "cycle_index",
        "cap_lag1_ah",
        "cap_roll3_ah",
        "cap_slope_3",
        "voltage_fft_energy",
    ],
}

CORE_FEATURE_NAMES: list[str] = [
    "cycle_index",
    "discharge_duration_s",
    "energy_wh",
    "c_rate",
    "v_mean",
    "v_std",
    "dq_dv_peak",
    "temp_mean_c",
    "temp_rise_c",
    "internal_resistance_ohm",
    "impedance_rct_ohm",
    "cap_roll3_ah",
]


@dataclass
class TabularBatteryDataset:
    X: np.ndarray
    conditions: np.ndarray
    physics_params: np.ndarray
    y_soc: np.ndarray
    y_soh: np.ndarray
    y_rul: np.ndarray
    y_capacity: np.ndarray
    cell_ids: np.ndarray
    cycle_indices: np.ndarray
    feature_names: list[str]
    is_right_censored: np.ndarray


def build_causal_feature_table(
    records: list[BatteryCycleRecord],
    drop_feature_groups: list[str] | None = None,
) -> TabularBatteryDataset:
    """Build strictly causal per-cycle features grouped by cell_id.

    Every lagged and rolling feature uses ONLY cycles <= t for the same cell.
    """
    drop_set = set(drop_feature_groups or [])
    dropped_cols: set[str] = set()
    for grp in drop_set:
        dropped_cols.update(FEATURE_GROUPS.get(grp, []))

    by_cell: dict[str, list[BatteryCycleRecord]] = {}
    for rec in records:
        by_cell.setdefault(rec.cell_id, []).append(rec)

    rows_x: list[list[float]] = []
    rows_cond: list[list[float]] = []
    rows_phys: list[list[float]] = []
    y_soc, y_soh, y_rul, y_cap = [], [], [], []
    cell_ids, cycle_indices, censored = [], [], []

    for cell_id, cell_recs in by_cell.items():
        ordered = sorted(cell_recs, key=lambda r: r.cycle_index)
        init_r = ordered[0].internal_resistance_ohm
        cap_hist: list[float] = []

        for rec in ordered:
            e_feat = extract_electrochemical_features(rec)
            t_feat = extract_thermal_features(rec)
            z_feat = extract_impedance_features(rec, initial_resistance_ohm=init_r)

            cap_lag1 = cap_hist[-1] if cap_hist else rec.nominal_capacity_ah
            cap_hist.append(rec.discharge_capacity_ah)
            window = cap_hist[-3:]
            cap_roll3 = float(np.mean(window))
            cap_slope = float((window[-1] - window[0]) / max(len(window) - 1, 1))
            v_fft = np.abs(np.fft.rfft(np.asarray(rec.voltage_v, dtype=float)))
            fft_energy = float(np.mean(v_fft[1:] ** 2)) if len(v_fft) > 1 else 0.0

            merged = {
                **e_feat,
                **t_feat,
                **z_feat,
                "cycle_index": float(rec.cycle_index),
                "cap_lag1_ah": float(cap_lag1),
                "cap_roll3_ah": cap_roll3,
                "cap_slope_3": cap_slope,
                "voltage_fft_energy": fft_energy,
            }

            vec = [0.0 if name in dropped_cols else float(merged[name]) for name in CORE_FEATURE_NAMES]
            rows_x.append(vec)
            rows_cond.append(
                [
                    float(rec.ambient_temp_c),
                    float(rec.c_rate),
                    float(rec.nominal_capacity_ah),
                    float(rec.cycle_index) / 500.0,
                ]
            )
            rows_phys.append(
                [
                    float(rec.internal_resistance_ohm),
                    float(z_feat["impedance_re_ohm"]),
                    float(z_feat["impedance_rct_ohm"]),
                    float(e_feat["v_mean"]),
                    float(t_feat["temp_mean_c"]),
                ]
            )
            y_soc.append(float(rec.soc_pct))
            y_soh.append(float(rec.soh_pct))
            y_rul.append(float(rec.rul_cycles) if rec.rul_cycles is not None else np.nan)
            y_cap.append(float(rec.discharge_capacity_ah))
            cell_ids.append(cell_id)
            cycle_indices.append(int(rec.cycle_index))
            censored.append(bool(rec.is_right_censored))

    return TabularBatteryDataset(
        X=np.asarray(rows_x, dtype=np.float32),
        conditions=np.asarray(rows_cond, dtype=np.float32),
        physics_params=np.asarray(rows_phys, dtype=np.float32),
        y_soc=np.asarray(y_soc, dtype=np.float32),
        y_soh=np.asarray(y_soh, dtype=np.float32),
        y_rul=np.asarray(y_rul, dtype=np.float32),
        y_capacity=np.asarray(y_cap, dtype=np.float32),
        cell_ids=np.asarray(cell_ids),
        cycle_indices=np.asarray(cycle_indices, dtype=np.int64),
        feature_names=list(CORE_FEATURE_NAMES),
        is_right_censored=np.asarray(censored, dtype=bool),
    )


def build_causal_sequences(
    dataset: TabularBatteryDataset,
    seq_len: int = 8,
) -> dict[str, np.ndarray]:
    """Create causal sliding windows strictly within each battery cell (no cross-cell bleed)."""
    xs, conds, phys, ys_soc, ys_soh, ys_rul, ys_cap, cids, cycs = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for cell_id in np.unique(dataset.cell_ids):
        idx = np.where(dataset.cell_ids == cell_id)[0]
        order = idx[np.argsort(dataset.cycle_indices[idx])]
        for pos in range(len(order)):
            start = max(0, pos - seq_len + 1)
            win = order[start : pos + 1]
            pad = seq_len - len(win)
            x_win = dataset.X[win]
            if pad > 0:
                x_win = np.vstack([np.repeat(x_win[:1], pad, axis=0), x_win])
            target_i = order[pos]
            xs.append(x_win)
            conds.append(dataset.conditions[target_i])
            phys.append(dataset.physics_params[target_i])
            ys_soc.append(dataset.y_soc[target_i])
            ys_soh.append(dataset.y_soh[target_i])
            ys_rul.append(dataset.y_rul[target_i])
            ys_cap.append(dataset.y_capacity[target_i])
            cids.append(cell_id)
            cycs.append(dataset.cycle_indices[target_i])

    return {
        "X_seq": np.asarray(xs, dtype=np.float32),
        "conditions": np.asarray(conds, dtype=np.float32),
        "physics_params": np.asarray(phys, dtype=np.float32),
        "y_soc": np.asarray(ys_soc, dtype=np.float32),
        "y_soh": np.asarray(ys_soh, dtype=np.float32),
        "y_rul": np.asarray(ys_rul, dtype=np.float32),
        "y_capacity": np.asarray(ys_cap, dtype=np.float32),
        "cell_ids": np.asarray(cids),
        "cycle_indices": np.asarray(cycs, dtype=np.int64),
    }
