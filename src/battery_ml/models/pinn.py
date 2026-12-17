"""Physics-Informed Neural Network (PINN) and Hybrid ECM-NN models."""

from __future__ import annotations

import torch
import torch.nn as nn


class BatteryPINN(nn.Module):
    """MLP/Sequence PINN trained with differentiable electrochemical constraints."""

    def __init__(self, input_dim: int = 12, hidden_dim: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, x_seq: torch.Tensor) -> dict[str, torch.Tensor]:
        x_last = x_seq[:, -1, :] if x_seq.ndim == 3 else x_seq
        raw = self.net(x_last)
        soc = torch.sigmoid(raw[:, 0]) * 100.0
        soh = torch.sigmoid(raw[:, 1]) * 105.0
        rul = torch.nn.functional.softplus(raw[:, 2]) * 10.0
        return {"soc": soc, "soh": soh, "rul": rul}
