"""Thermal feature extraction for battery cycling telemetry."""

from __future__ import annotations

import numpy as np

from battery_ml.ingestion.schema_validation import BatteryCycleRecord


def extract_thermal_features(record: BatteryCycleRecord) -> dict[str, float]:
    """Compute causal thermal statistics from cycle temperature trajectory."""
    temp = np.asarray(record.temperature_c, dtype=float)
    t = np.asarray(record.time_s, dtype=float)
    dt = np.diff(t)
    dtemp = np.diff(temp)
    valid = dt > 1e-6
    max_rate = float(np.max(np.abs(dtemp[valid] / dt[valid]))) if np.any(valid) else 0.0
    dt_full = np.diff(t, prepend=t[0])
    thermal_integral = float(np.sum(np.maximum(temp - record.ambient_temp_c, 0.0) * dt_full))

    return {
        "temp_mean_c": float(np.mean(temp)),
        "temp_max_c": float(np.max(temp)),
        "temp_std_c": float(np.std(temp)),
        "temp_rise_c": float(np.max(temp) - temp[0]),
        "temp_max_rate_c_per_s": max_rate,
        "thermal_integral_c_s": thermal_integral,
        "ambient_temp_c": float(record.ambient_temp_c),
    }
