"""Lumped-parameter lithium-ion battery thermal dynamics.

C_th * dT/dt = I^2 * R_int - hA * (T - T_amb)
"""

from __future__ import annotations

import numpy as np


def simulate_lumped_thermal(
    current_a: np.ndarray,
    time_s: np.ndarray,
    r_int_ohm: float = 0.045,
    ambient_temp_c: float = 24.0,
    initial_temp_c: float | None = None,
    thermal_mass_j_per_k: float = 42.0,
    heat_transfer_w_per_k: float = 0.08,
) -> np.ndarray:
    """Integrate lumped thermal ODE using semi-implicit Euler for stability."""
    i_arr = np.asarray(current_a, dtype=float)
    t_arr = np.asarray(time_s, dtype=float)
    temp = np.zeros(len(t_arr), dtype=float)
    temp[0] = ambient_temp_c if initial_temp_c is None else initial_temp_c

    for k in range(1, len(t_arr)):
        dt = max(t_arr[k] - t_arr[k - 1], 0.0)
        q_gen = (i_arr[k - 1] ** 2) * r_int_ohm
        alpha = (heat_transfer_w_per_k / thermal_mass_j_per_k) * dt
        temp[k] = (temp[k - 1] + (q_gen / thermal_mass_j_per_k) * dt + alpha * ambient_temp_c) / (
            1.0 + alpha
        )
    return temp
