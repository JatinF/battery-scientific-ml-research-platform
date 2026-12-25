"""Temporal Transformer and Transformer Autoencoder for battery forecasting and anomaly detection."""

from __future__ import annotations

import math

import torch
from torch import nn


class CyclePositionalEncoding(nn.Module):
    """Sinusoidal time/cycle-aware positional encoding."""

    pe: torch.Tensor

    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class TemporalTransformer(nn.Module):
    def __init__(
        self,
        input_dim: int = 12,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)
        self.pos = CyclePositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 3))

    def forward(self, x_seq: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.encoder(self.pos(self.proj(x_seq)))
        pred = self.head(h[:, -1, :])
        return {"soc": pred[:, 0], "soh": pred[:, 1], "rul": pred[:, 2]}


class TransformerAutoencoder(nn.Module):
    """Sequence reconstruction autoencoder for battery anomaly scoring."""

    def __init__(self, input_dim: int = 12, d_model: int = 32, n_heads: int = 4) -> None:
        super().__init__()
        self.in_proj = nn.Linear(input_dim, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.out_proj = nn.Linear(d_model, input_dim)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        return self.out_proj(self.encoder(self.in_proj(x_seq)))

    def anomaly_score(self, x_seq: torch.Tensor) -> torch.Tensor:
        recon = self.forward(x_seq)
        return torch.mean((x_seq - recon) ** 2, dim=(1, 2))
