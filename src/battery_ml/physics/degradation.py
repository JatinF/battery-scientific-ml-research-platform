"""Electrochemical capacity degradation and recovery-aware trend constraints."""

from __future__ import annotations

import numpy as np
import torch


def compute_soh_pct(capacity_ah: np.ndarray | float, reference_capacity_ah: float) -> np.ndarray | float:
    """SOH_t = (Q_t / Q_ref) * 100."""
    if reference_capacity_ah <= 0.0:
        raise ValueError("reference_capacity_ah must be positive")
    return (np.asarray(capacity_ah, dtype=float) / reference_capacity_ah) * 100.0


def arrhenius_sei_capacity_fade(
    cycles: np.ndarray,
    ambient_temp_c: float = 24.0,
    c_rate: float = 1.0,
    base_fade_rate: float = 0.0018,
) -> np.ndarray:
    """Semi-empirical SEI + cyclic aging capacity retention factor in (0, 1]."""
    t_kelvin = ambient_temp_c + 273.15
    t_ref = 297.15
    arrhenius = np.exp(1200.0 * (1.0 / t_ref - 1.0 / t_kelvin))
    stress = (0.7 + 0.3 * c_rate) * arrhenius
    cyc = np.asarray(cycles, dtype=float)
    fade = base_fade_rate * stress * (0.65 * cyc + 0.35 * np.sqrt(np.maximum(cyc, 0.0)) * 4.0)
    return np.clip(1.0 - fade, 0.45, 1.0)


def recovery_aware_degradation_loss(
    soh_pred_seq: torch.Tensor,
    recovery_tolerance_pct: float = 1.5,
) -> torch.Tensor:
    """Penalize unphysical large SOH jumps while allowing small relaxation/temperature recovery."""
    if soh_pred_seq.ndim < 2 or soh_pred_seq.shape[-1] < 2:
        return torch.tensor(0.0, device=soh_pred_seq.device, dtype=soh_pred_seq.dtype)
    delta = soh_pred_seq[..., 1:] - soh_pred_seq[..., :-1]
    excess_increase = torch.relu(delta - recovery_tolerance_pct)
    return torch.mean(excess_increase**2)
