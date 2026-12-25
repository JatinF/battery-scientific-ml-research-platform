"""BatteryFusion: Experimental Physics-Informed Temporal Transformer Architecture.

Combines:
- Temporal Transformer encoder (or MLP fallback when attention is ablated)
- Cycle-aware positional encoding
- Operating-condition encoder
- Physics parameter encoder (ECM resistance/impedance/thermal parameters)
- Multi-head Cross-Attention Fusion between temporal and scientific tokens
- Physics Residual Layer
- Multitask heads (SOC, SOH, RUL, Capacity) with heteroscedastic uncertainty (log_var)

Every component is independently toggleable via BatteryFusionConfig for controlled
ablation studies (ABL-001 through ABL-010).
"""

from __future__ import annotations

import torch
from torch import nn

from battery_ml.config import BatteryFusionConfig
from battery_ml.models.transformer import CyclePositionalEncoding


class BatteryFusion(nn.Module):
    def __init__(self, cfg: BatteryFusionConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or BatteryFusionConfig()
        d = self.cfg.d_model

        self.temporal_proj = nn.Linear(self.cfg.input_dim, d)
        self.pos_enc = CyclePositionalEncoding(d)

        if self.cfg.use_attention:
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d,
                nhead=self.cfg.n_heads,
                dim_feedforward=d * 2,
                dropout=self.cfg.dropout,
                activation="gelu",
                batch_first=True,
            )
            self.temporal_encoder: nn.Module = nn.TransformerEncoder(
                enc_layer, num_layers=self.cfg.n_layers
            )
        else:
            self.temporal_encoder = nn.Sequential(
                nn.Linear(d, d),
                nn.GELU(),
                nn.Dropout(self.cfg.dropout),
                nn.Linear(d, d),
            )

        self.condition_encoder = nn.Sequential(
            nn.Linear(self.cfg.condition_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
        )

        self.physics_encoder = nn.Sequential(
            nn.Linear(self.cfg.physics_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
        )

        self.cross_attn: nn.MultiheadAttention | None
        if self.cfg.use_cross_attention:
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=d,
                num_heads=self.cfg.n_heads,
                dropout=self.cfg.dropout,
                batch_first=True,
            )
        else:
            self.cross_attn = None

        self.fusion_norm = nn.LayerNorm(d)
        self.physics_residual = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, d),
        )

        self.soc_head = nn.Linear(d, 2 if self.cfg.use_uncertainty else 1)
        self.soh_head = nn.Linear(d, 2 if self.cfg.use_uncertainty else 1)
        self.rul_head = nn.Linear(d, 2 if self.cfg.use_uncertainty else 1)
        self.cap_head = nn.Linear(d, 1)
        self.seq_soh_head = nn.Linear(d, 1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        x_seq: torch.Tensor,
        conditions: torch.Tensor,
        physics_params: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        # 1. Temporal branch: [B, T, input_dim] -> [B, T, d]
        t_tokens = self.pos_enc(self.temporal_proj(x_seq))
        t_encoded = self.temporal_encoder(t_tokens)
        soh_seq = torch.sigmoid(self.seq_soh_head(t_encoded).squeeze(-1)) * 105.0

        # 2. Scientific context tokens: [B, 2, d]
        c_tok = self.condition_encoder(conditions).unsqueeze(1)
        if self.cfg.use_physics_encoder:
            p_tok = self.physics_encoder(physics_params).unsqueeze(1)
        else:
            p_tok = torch.zeros_like(c_tok)
        sci_tokens = torch.cat([c_tok, p_tok], dim=1)

        # 3. Cross-Attention Fusion
        q = t_encoded[:, -1:, :]
        if self.cfg.use_cross_attention and self.cross_attn is not None:
            fused, _ = self.cross_attn(query=q, key=sci_tokens, value=sci_tokens)
            h = self.fusion_norm(q.squeeze(1) + fused.squeeze(1))
        else:
            h = self.fusion_norm(q.squeeze(1) + sci_tokens.mean(dim=1))

        # 4. Physics Residual Layer
        if self.cfg.use_physics_residual:
            h = h + self.physics_residual(h)

        # 5. Prediction & Uncertainty Heads
        soc_raw = self.soc_head(h)
        soh_raw = self.soh_head(h)
        rul_raw = self.rul_head(h)

        soc = torch.sigmoid(soc_raw[:, 0]) * 100.0
        soh = torch.sigmoid(soh_raw[:, 0]) * 105.0
        rul = torch.nn.functional.softplus(rul_raw[:, 0]) * 20.0
        capacity = torch.nn.functional.softplus(self.cap_head(h).squeeze(-1))

        out: dict[str, torch.Tensor] = {
            "soc": soc,
            "soh": soh,
            "rul": rul,
            "capacity": capacity,
            "soh_seq": soh_seq,
        }
        if self.cfg.use_uncertainty:
            out["soc_std"] = torch.nn.functional.softplus(soc_raw[:, 1]) + 1e-3
            out["soh_std"] = torch.nn.functional.softplus(soh_raw[:, 1]) + 1e-3
            out["rul_std"] = torch.nn.functional.softplus(rul_raw[:, 1]) + 1e-3
        return out
