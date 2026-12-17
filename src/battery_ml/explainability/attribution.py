"""Scientific explainability: Integrated Gradients and feature sensitivity analysis."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def integrated_gradients_batteryfusion(
    model: nn.Module,
    x_seq: torch.Tensor,
    conditions: torch.Tensor,
    physics_params: torch.Tensor,
    target_key: str = "soh",
    steps: int = 16,
) -> np.ndarray:
    """Compute Integrated Gradients attribution over input sequence features."""
    model.eval()
    baseline = torch.zeros_like(x_seq)
    total_grad = torch.zeros_like(x_seq)

    for alpha in torch.linspace(0.0, 1.0, steps):
        x_interp = (baseline + alpha * (x_seq - baseline)).detach().requires_grad_(True)
        out = model(x_interp, conditions, physics_params)
        target = out[target_key].sum()
        model.zero_grad()
        target.backward()
        if x_interp.grad is not None:
            total_grad += x_interp.grad.detach()

    avg_grad = total_grad / float(steps)
    ig = (x_seq - baseline) * avg_grad
    return ig.abs().mean(dim=(0, 1)).cpu().numpy()
