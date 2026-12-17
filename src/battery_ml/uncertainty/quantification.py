"""Uncertainty quantification (MC Dropout, Deep Ensembles) and OOD detection."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def mc_dropout_predict(
    model: nn.Module,
    x_seq: torch.Tensor,
    conditions: torch.Tensor | None = None,
    physics_params: torch.Tensor | None = None,
    n_samples: int = 15,
) -> dict[str, np.ndarray]:
    """Run stochastic forward passes with dropout enabled for epistemic uncertainty."""
    was_training = model.training
    model.train()
    soh_samples, soc_samples, rul_samples = [], [], []
    with torch.no_grad():
        for _ in range(n_samples):
            if conditions is not None and physics_params is not None:
                out = model(x_seq, conditions, physics_params)
            else:
                out = model(x_seq)
            soh_samples.append(out["soh"].cpu().numpy())
            soc_samples.append(out["soc"].cpu().numpy())
            rul_samples.append(out["rul"].cpu().numpy())
    if not was_training:
        model.eval()
    soh_arr = np.stack(soh_samples, axis=0)
    soc_arr = np.stack(soc_samples, axis=0)
    rul_arr = np.stack(rul_samples, axis=0)
    return {
        "soh_mean": np.mean(soh_arr, axis=0),
        "soh_std": np.std(soh_arr, axis=0) + 1e-4,
        "soc_mean": np.mean(soc_arr, axis=0),
        "soc_std": np.std(soc_arr, axis=0) + 1e-4,
        "rul_mean": np.mean(rul_arr, axis=0),
        "rul_std": np.std(rul_arr, axis=0) + 1e-4,
    }


def ood_zscore_detector(
    x_train: np.ndarray,
    x_eval: np.ndarray,
    threshold: float = 3.0,
) -> dict[str, np.ndarray | float]:
    """Flag out-of-distribution samples using train-set feature z-score norm."""
    mean = np.mean(x_train, axis=0)
    std = np.where(np.std(x_train, axis=0) < 1e-6, 1.0, np.std(x_train, axis=0))
    z = np.abs((x_eval - mean) / std)
    scores = np.mean(z, axis=-1)
    flags = scores > threshold
    return {
        "ood_scores": scores,
        "ood_flags": flags,
        "ood_rate": float(np.mean(flags)),
    }
