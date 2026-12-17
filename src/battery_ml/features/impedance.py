"""Electrochemical impedance and internal resistance feature extraction."""

from __future__ import annotations

from battery_ml.ingestion.schema_validation import BatteryCycleRecord


def extract_impedance_features(
    record: BatteryCycleRecord,
    initial_resistance_ohm: float | None = None,
) -> dict[str, float]:
    """Extract ohmic resistance, charge-transfer impedance, and causal resistance growth."""
    r0 = float(record.internal_resistance_ohm)
    re = float(record.impedance_re_ohm) if record.impedance_re_ohm is not None else r0 * 0.65
    rct = float(record.impedance_rct_ohm) if record.impedance_rct_ohm is not None else r0 * 0.35
    ref = initial_resistance_ohm if (initial_resistance_ohm and initial_resistance_ohm > 0) else r0
    return {
        "internal_resistance_ohm": r0,
        "impedance_re_ohm": re,
        "impedance_rct_ohm": rct,
        "resistance_growth_ratio": float(r0 / ref),
    }
