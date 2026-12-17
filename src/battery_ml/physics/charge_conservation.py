"""Coulomb counting and charge conservation equations.

Sign convention: positive current I > 0 denotes discharge.
SOC_t = SOC_0 - (1 / (3600 * Q_Ah)) * integral_0^t I(tau) dtau
"""

from __future__ import annotations

import numpy as np
import torch


def coulomb_count_soc(
    current_a: np.ndarray,
    time_s: np.ndarray,
    capacity_ah: float,
    soc_init: float = 1.0,
) -> np.ndarray:
    """Compute fractional SOC trajectory in [0, 1] via trapezoidal Coulomb counting."""
    if capacity_ah <= 0.0:
        raise ValueError("capacity_ah must be positive")
    i_arr = np.asarray(current_a, dtype=float)
    t_arr = np.asarray(time_s, dtype=float)
    dt = np.diff(t_arr, prepend=t_arr[0])
    i_mid = 0.5 * (i_arr + np.concatenate(([i_arr[0]], i_arr[:-1])))
    dq_ah = np.cumsum(i_mid * dt) / 3600.0
    soc = soc_init - dq_ah / capacity_ah
    return np.clip(soc, 0.0, 1.0)


def charge_conservation_residual(
    soc_pred_pct: torch.Tensor,
    soc_coulomb_pct: torch.Tensor,
) -> torch.Tensor:
    """Differentiable MSE residual between predicted SOC (%) and Coulomb-counted SOC (%)."""
    return torch.mean((soc_pred_pct - soc_coulomb_pct) ** 2)
