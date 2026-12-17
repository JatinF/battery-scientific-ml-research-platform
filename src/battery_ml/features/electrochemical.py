"""Electrochemical feature extraction (strictly causal per cycle)."""

from __future__ import annotations

import numpy as np

from battery_ml.ingestion.schema_validation import BatteryCycleRecord


def compute_incremental_capacity(
    voltage_v: np.ndarray,
    current_a: np.ndarray,
    time_s: np.ndarray,
    bins: int = 16,
) -> tuple[float, float]:
    """Compute peak dQ/dV (Ah/V) and voltage at peak dQ/dV using cumulative discharge."""
    dt = np.diff(time_s, prepend=time_s[0])
    q_ah = np.cumsum(np.maximum(current_a, 0.0) * dt) / 3600.0
    v_min, v_max = float(np.min(voltage_v)), float(np.max(voltage_v))
    if v_max - v_min < 1e-4:
        return 0.0, float(np.mean(voltage_v))

    edges = np.linspace(v_min, v_max, bins + 1)
    dq_dv = []
    centers = []
    for i in range(bins):
        mask = (voltage_v >= edges[i]) & (voltage_v <= edges[i + 1])
        if np.sum(mask) >= 2:
            dv = max(edges[i + 1] - edges[i], 1e-4)
            dq = float(np.max(q_ah[mask]) - np.min(q_ah[mask]))
            dq_dv.append(dq / dv)
            centers.append(0.5 * (edges[i] + edges[i + 1]))
    if not dq_dv:
        return 0.0, float(np.mean(voltage_v))
    idx = int(np.argmax(dq_dv))
    return float(dq_dv[idx]), float(centers[idx])


def compute_differential_voltage(
    voltage_v: np.ndarray,
    current_a: np.ndarray,
    time_s: np.ndarray,
) -> float:
    """Compute mean absolute dV/dQ (V/Ah) across the discharge curve."""
    dt = np.diff(time_s, prepend=time_s[0])
    q_ah = np.cumsum(np.maximum(current_a, 0.0) * dt) / 3600.0
    dq = np.diff(q_ah)
    dv = np.diff(voltage_v)
    valid = np.abs(dq) > 1e-5
    if not np.any(valid):
        return 0.0
    return float(np.mean(np.abs(dv[valid] / dq[valid])))


def extract_electrochemical_features(record: BatteryCycleRecord) -> dict[str, float]:
    """Extract causal electrochemical features from a single cycle record."""
    v = np.asarray(record.voltage_v, dtype=float)
    i = np.asarray(record.current_a, dtype=float)
    t = np.asarray(record.time_s, dtype=float)

    duration_s = float(max(t[-1] - t[0], 1e-3))
    dt = np.diff(t, prepend=t[0])
    energy_wh = float(np.sum(v * np.maximum(i, 0.0) * dt) / 3600.0)
    mean_power_w = float(np.mean(v * np.maximum(i, 0.0)))
    dq_dv_peak, dq_dv_peak_v = compute_incremental_capacity(v, i, t)
    dv_dq_mean = compute_differential_voltage(v, i, t)

    return {
        "discharge_duration_s": duration_s,
        "discharge_capacity_ah": float(record.discharge_capacity_ah),
        "energy_wh": energy_wh,
        "mean_power_w": mean_power_w,
        "c_rate": float(record.c_rate),
        "v_mean": float(np.mean(v)),
        "v_std": float(np.std(v)),
        "v_min": float(np.min(v)),
        "v_max": float(np.max(v)),
        "dq_dv_peak": dq_dv_peak,
        "dq_dv_peak_v": dq_dv_peak_v,
        "dv_dq_mean": dv_dq_mean,
    }
