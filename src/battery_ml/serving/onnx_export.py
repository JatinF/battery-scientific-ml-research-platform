"""ONNX export utility for supported PyTorch battery models."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn


class BatteryFusionONNXWrapper(nn.Module):
    """Wraps BatteryFusion dict outputs into a tuple (soc, soh, rul, capacity) for ONNX export."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self, x_seq: torch.Tensor, conditions: torch.Tensor, physics_params: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.model(x_seq, conditions, physics_params)
        return out["soc"], out["soh"], out["rul"], out["capacity"]


def export_batteryfusion_onnx(
    model: nn.Module,
    output_path: str | Path,
    seq_len: int = 8,
    input_dim: int = 12,
    condition_dim: int = 4,
    physics_dim: int = 5,
) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    wrapper = BatteryFusionONNXWrapper(model).eval()
    dummy_x = torch.randn(1, seq_len, input_dim)
    dummy_c = torch.randn(1, condition_dim)
    dummy_p = torch.randn(1, physics_dim)
    torch.onnx.export(
        wrapper,
        (dummy_x, dummy_c, dummy_p),
        str(out),
        input_names=["x_seq", "conditions", "physics_params"],
        output_names=["soc", "soh", "rul", "capacity"],
        dynamic_axes={"x_seq": {0: "batch"}, "conditions": {0: "batch"}, "physics_params": {0: "batch"}},
        opset_version=17,
    )
    return out
