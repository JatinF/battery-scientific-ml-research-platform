"""LSTM sequential battery health and RUL predictor."""

from __future__ import annotations

import torch
import torch.nn as nn


class BatteryLSTM(nn.Module):
    def __init__(
        self,
        input_dim: int = 12,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
            nn.Linear(32, 3),
        )

    def forward(self, x_seq: torch.Tensor) -> dict[str, torch.Tensor]:
        out, _ = self.lstm(x_seq)
        pred = self.head(out[:, -1, :])
        return {"soc": pred[:, 0], "soh": pred[:, 1], "rul": pred[:, 2]}
