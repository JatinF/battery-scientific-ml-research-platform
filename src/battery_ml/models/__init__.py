"""Deep learning, physics-informed, and BatteryFusion model architectures."""

from battery_ml.models.batteryfusion import BatteryFusion
from battery_ml.models.gru import BatteryGRU
from battery_ml.models.lstm import BatteryLSTM
from battery_ml.models.multitask import MultitaskBatteryNet, build_tensorflow_baseline
from battery_ml.models.pinn import BatteryPINN
from battery_ml.models.self_supervised import MaskedTimeSeriesTransformer
from battery_ml.models.tcn import BatteryTCN
from battery_ml.models.transformer import (
    CyclePositionalEncoding,
    TemporalTransformer,
    TransformerAutoencoder,
)

__all__ = [
    "BatteryFusion",
    "BatteryGRU",
    "BatteryLSTM",
    "BatteryPINN",
    "BatteryTCN",
    "CyclePositionalEncoding",
    "MaskedTimeSeriesTransformer",
    "MultitaskBatteryNet",
    "TemporalTransformer",
    "TransformerAutoencoder",
    "build_tensorflow_baseline",
]
