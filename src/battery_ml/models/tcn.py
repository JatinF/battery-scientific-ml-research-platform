"""Temporal Convolutional Network (TCN) for long-horizon battery degradation."""

from __future__ import annotations

import torch
import torch.nn as nn


class CausalConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.1) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, padding=self.pad, dilation=dilation)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.res = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        if self.pad > 0:
            h = h[:, :, :-self.pad]
        h = self.drop(self.act(h))
        return h + self.res(x)


class BatteryTCN(nn.Module):
    def __init__(self, input_dim: int = 12, channels: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            CausalConvBlock(input_dim, channels, kernel_size=3, dilation=1, dropout=dropout),
            CausalConvBlock(channels, channels, kernel_size=3, dilation=2, dropout=dropout),
        )
        self.head = nn.Linear(channels, 3)

    def forward(self, x_seq: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.net(x_seq.transpose(1, 2))[:, :, -1]
        pred = self.head(h)
        return {"soc": pred[:, 0], "soh": pred[:, 1], "rul": pred[:, 2]}
