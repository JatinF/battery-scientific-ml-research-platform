"""Self-Supervised Masked Time-Series Transformer for battery representation learning."""

from __future__ import annotations

import torch
import torch.nn as nn

from battery_ml.models.transformer import CyclePositionalEncoding


class MaskedTimeSeriesTransformer(nn.Module):
    """Pretrains a temporal encoder by reconstructing masked time steps."""

    def __init__(self, input_dim: int = 12, d_model: int = 64, n_heads: int = 4, n_layers: int = 2) -> None:
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)
        self.pos = CyclePositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2, activation="gelu", batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.recon_head = nn.Linear(d_model, input_dim)

    def encode(self, x_seq: torch.Tensor) -> torch.Tensor:
        return self.encoder(self.pos(self.proj(x_seq)))

    def forward(self, x_seq: torch.Tensor, mask_ratio: float = 0.25) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.proj(x_seq)
        bsz, seq_len, _ = h.shape
        mask = torch.rand(bsz, seq_len, device=x_seq.device) < mask_ratio
        if not torch.any(mask):
            mask[:, -1] = True
        h = torch.where(mask.unsqueeze(-1), self.mask_token.expand_as(h), h)
        encoded = self.encoder(self.pos(h))
        recon = self.recon_head(encoded)
        loss = torch.mean((recon[mask] - x_seq[mask]) ** 2)
        return recon, loss
