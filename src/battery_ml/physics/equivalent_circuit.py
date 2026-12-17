"""Thevenin 1-RC Equivalent Circuit Model (ECM) and chemistry-specific OCV curves.

V_t = OCV(SOC_t) - I_t * R_0 - V_{RC,t}
Positive current denotes discharge.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class ChemistryECMParams:
    chemistry: str
    nominal_capacity_ah: float
    v_min: float
    v_max: float
    r0_ohm: float
    r1_ohm: float
    c1_farad: float


CHEMISTRY_PROFILES: dict[str, ChemistryECMParams] = {
    "LCO/Graphite": ChemistryECMParams("LCO/Graphite", 2.0, 2.5, 4.2, 0.045, 0.025, 1800.0),
    "LFP/Graphite": ChemistryECMParams("LFP/Graphite", 1.1, 2.0, 3.6, 0.018, 0.012, 2400.0),
    "NMC/Graphite": ChemistryECMParams("NMC/Graphite", 4.8, 2.5, 4.2, 0.022, 0.015, 3200.0),
}


def ocv_from_soc_np(soc: np.ndarray, chemistry: str = "LCO/Graphite") -> np.ndarray:
    """Smooth chemistry-specific OCV(SOC) curve for fractional SOC in [0, 1]."""
    s = np.clip(np.asarray(soc, dtype=float), 1e-4, 1.0 - 1e-4)
    if "LFP" in chemistry.upper():
        return 3.22 + 0.16 * np.tanh(8.0 * (s - 0.15)) + 0.18 * (s**3) - 0.12 * np.exp(-25.0 * s)
    if "NMC" in chemistry.upper():
        return 3.35 + 0.78 * s + 0.09 * np.sin(np.pi * s) - 0.15 * np.exp(-18.0 * s)
    # Default LCO/Graphite
    return 3.40 + 0.76 * s + 0.06 * np.sin(np.pi * s) - 0.18 * np.exp(-16.0 * s)


def ocv_from_soc_torch(soc_frac: torch.Tensor) -> torch.Tensor:
    """Differentiable OCV(SOC) approximation for LCO/NMC cells (fractional SOC in [0, 1])."""
    s = torch.clamp(soc_frac, 1e-4, 1.0 - 1e-4)
    return 3.40 + 0.76 * s + 0.06 * torch.sin(torch.pi * s) - 0.18 * torch.exp(-16.0 * s)


def simulate_thevenin_ecm(
    current_a: np.ndarray,
    time_s: np.ndarray,
    params: ChemistryECMParams,
    soc_init: float = 1.0,
    soh_frac: float = 1.0,
) -> dict[str, np.ndarray]:
    """Simulate 1-RC Thevenin ECM voltage, polarization V_RC, and SOC."""
    i_arr = np.asarray(current_a, dtype=float)
    t_arr = np.asarray(time_s, dtype=float)
    n = len(t_arr)
    q_eff = max(params.nominal_capacity_ah * soh_frac, 1e-3)
    r0 = params.r0_ohm * (1.0 + 1.2 * (1.0 - soh_frac))
    r1 = params.r1_ohm * (1.0 + 0.8 * (1.0 - soh_frac))
    tau = max(r1 * params.c1_farad, 1e-3)

    soc = np.zeros(n, dtype=float)
    v_rc = np.zeros(n, dtype=float)
    soc[0] = np.clip(soc_init, 0.0, 1.0)

    for k in range(1, n):
        dt = max(t_arr[k] - t_arr[k - 1], 0.0)
        soc[k] = np.clip(soc[k - 1] - (i_arr[k - 1] * dt) / (3600.0 * q_eff), 0.0, 1.0)
        decay = np.exp(-dt / tau)
        v_rc[k] = v_rc[k - 1] * decay + r1 * (1.0 - decay) * i_arr[k - 1]

    ocv = ocv_from_soc_np(soc, chemistry=params.chemistry)
    voltage = ocv - i_arr * r0 - v_rc
    return {
        "voltage_v": voltage,
        "ocv_v": ocv,
        "v_rc_v": v_rc,
        "soc_frac": soc,
        "r0_eff_ohm": np.full(n, r0, dtype=float),
    }


def ecm_voltage_residual(
    v_measured: torch.Tensor,
    soc_pred_pct: torch.Tensor,
    current_a: torch.Tensor,
    r0_ohm: torch.Tensor,
    v_rc: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable voltage residual ||V_meas - (OCV(SOC) - I*R0 - V_RC)||^2."""
    ocv = ocv_from_soc_torch(soc_pred_pct / 100.0)
    v_pol = v_rc if v_rc is not None else torch.zeros_like(v_measured)
    v_ecm = ocv - current_a * r0_ohm - v_pol
    return torch.mean((v_measured - v_ecm) ** 2)
