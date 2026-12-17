"""Multitask Neural Network and optional TensorFlow interoperability baseline."""

from __future__ import annotations

import importlib.util

import torch
import torch.nn as nn


class MultitaskBatteryNet(nn.Module):
    """Shared trunk with dedicated SOC, SOH, RUL, and Capacity heads."""

    def __init__(self, input_dim: int = 12, hidden_dim: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.soc_head = nn.Linear(hidden_dim, 1)
        self.soh_head = nn.Linear(hidden_dim, 1)
        self.rul_head = nn.Linear(hidden_dim, 1)
        self.cap_head = nn.Linear(hidden_dim, 1)

    def forward(self, x_seq: torch.Tensor) -> dict[str, torch.Tensor]:
        x = x_seq[:, -1, :] if x_seq.ndim == 3 else x_seq
        h = self.trunk(x)
        return {
            "soc": torch.sigmoid(self.soc_head(h).squeeze(-1)) * 100.0,
            "soh": torch.sigmoid(self.soh_head(h).squeeze(-1)) * 105.0,
            "rul": torch.nn.functional.softplus(self.rul_head(h).squeeze(-1)) * 10.0,
            "capacity": torch.nn.functional.softplus(self.cap_head(h).squeeze(-1)),
        }


def build_tensorflow_baseline(input_dim: int = 12):
    """Complementary TensorFlow/Keras baseline when tensorflow is installed."""
    if importlib.util.find_spec("tensorflow") is None:
        raise ImportError("tensorflow is not installed. Install with `pip install -e '.[tf]'`.")
    import tensorflow as tf  # type: ignore

    inputs = tf.keras.Input(shape=(input_dim,))
    x = tf.keras.layers.Dense(64, activation="gelu")(inputs)
    x = tf.keras.layers.Dropout(0.1)(x)
    x = tf.keras.layers.Dense(32, activation="gelu")(x)
    outputs = tf.keras.layers.Dense(3)(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="tf_battery_baseline")
    model.compile(optimizer="adam", loss="huber")
    return model
