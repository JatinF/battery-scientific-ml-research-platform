"""Scientific feature engineering modules."""

from battery_ml.features.electrochemical import (
    compute_differential_voltage,
    compute_incremental_capacity,
    extract_electrochemical_features,
)
from battery_ml.features.impedance import extract_impedance_features
from battery_ml.features.temporal import (
    CORE_FEATURE_NAMES,
    FEATURE_GROUPS,
    TabularBatteryDataset,
    build_causal_feature_table,
    build_causal_sequences,
)
from battery_ml.features.thermal import extract_thermal_features

__all__ = [
    "CORE_FEATURE_NAMES",
    "FEATURE_GROUPS",
    "TabularBatteryDataset",
    "build_causal_feature_table",
    "build_causal_sequences",
    "compute_differential_voltage",
    "compute_incremental_capacity",
    "extract_electrochemical_features",
    "extract_impedance_features",
    "extract_thermal_features",
]
