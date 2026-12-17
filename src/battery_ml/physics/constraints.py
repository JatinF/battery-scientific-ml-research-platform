"""Composite differentiable Physics-Informed Loss and constraint violation metrics.

L_total = L_pred + l1*L_voltage + l2*L_conservation + l3*L_degradation + l4*L_bounds + l5*L_reg
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from battery_ml.config import PhysicsLossConfig
from battery_ml.physics.charge_conservation import charge_conservation_residual
from battery_ml.physics.degradation import recovery_aware_degradation_loss
from battery_ml.physics.equivalent_circuit import ecm_voltage_residual


def boundary_violation_loss(
    soc_pred_pct: torch.Tensor,
    soh_pred_pct: torch.Tensor,
    rul_pred: torch.Tensor,
) -> torch.Tensor:
    """Penalize predictions outside physically feasible intervals."""
    soc_pen = torch.relu(-soc_pred_pct) ** 2 + torch.relu(soc_pred_pct - 100.0) ** 2
    soh_pen = torch.relu(-soh_pred_pct) ** 2 + torch.relu(soh_pred_pct - 105.0) ** 2
    rul_pen = torch.relu(-rul_pred) ** 2
    return torch.mean(soc_pen + soh_pen + rul_pen)


class PhysicsInformedLoss(nn.Module):
    """Multi-objective physics-informed loss with Huber prediction terms and physical residuals."""

    def __init__(self, cfg: PhysicsLossConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or PhysicsLossConfig()
        self.huber = nn.SmoothL1Loss(beta=2.0)

    def forward(
        self,
        preds: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
        physics_context: dict[str, torch.Tensor] | None = None,
        model: nn.Module | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        l_soh = self.huber(preds["soh"], targets["soh"])
        l_soc = self.huber(preds["soc"], targets["soc"])
        valid_rul = ~torch.isnan(targets["rul"])
        if torch.any(valid_rul):
            l_rul = self.huber(preds["rul"][valid_rul], targets["rul"][valid_rul])
        else:
            l_rul = torch.tensor(0.0, device=l_soh.device)
        l_pred = l_soh + 0.5 * l_soc + 0.05 * l_rul

        if not self.cfg.enabled:
            return l_pred, {"l_pred": float(l_pred.item()), "l_total": float(l_pred.item())}

        ctx = physics_context or {}
        if {"voltage_v", "current_a", "r0_ohm"}.issubset(ctx.keys()):
            l_volt = ecm_voltage_residual(
                ctx["voltage_v"], preds["soc"], ctx["current_a"], ctx["r0_ohm"]
            )
        else:
            l_volt = torch.tensor(0.0, device=l_soh.device)

        if "soc_coulomb_pct" in ctx:
            l_cons = charge_conservation_residual(preds["soc"], ctx["soc_coulomb_pct"])
        else:
            l_cons = torch.tensor(0.0, device=l_soh.device)

        if "soh_seq" in preds:
            l_deg = recovery_aware_degradation_loss(
                preds["soh_seq"], recovery_tolerance_pct=self.cfg.recovery_tolerance_pct
            )
        else:
            l_deg = torch.tensor(0.0, device=l_soh.device)

        l_bounds = boundary_violation_loss(preds["soc"], preds["soh"], preds["rul"])

        if model is not None and self.cfg.lambda_regularization > 0:
            l_reg = sum(torch.sum(p**2) for p in model.parameters() if p.requires_grad)
        else:
            l_reg = torch.tensor(0.0, device=l_soh.device)

        total = (
            l_pred
            + self.cfg.lambda_voltage * l_volt
            + self.cfg.lambda_conservation * l_cons
            + self.cfg.lambda_degradation * l_deg
            + self.cfg.lambda_bounds * l_bounds
            + self.cfg.lambda_regularization * l_reg
        )
        breakdown = {
            "l_pred": float(l_pred.item()),
            "l_voltage": float(l_volt.item()),
            "l_conservation": float(l_cons.item()),
            "l_degradation": float(l_deg.item()),
            "l_bounds": float(l_bounds.item()),
            "l_total": float(total.item()),
        }
        return total, breakdown


def compute_physics_violation_rate(
    soc_pred_pct: np.ndarray,
    soh_pred_pct: np.ndarray,
    rul_pred: np.ndarray,
) -> dict[str, float]:
    """Compute fraction of predictions violating physical feasibility bounds."""
    soc = np.asarray(soc_pred_pct, dtype=float)
    soh = np.asarray(soh_pred_pct, dtype=float)
    rul = np.asarray(rul_pred, dtype=float)
    soc_viol = np.mean((soc < 0.0) | (soc > 100.0))
    soh_viol = np.mean((soh < 0.0) | (soh > 105.0))
    rul_viol = np.mean(rul < 0.0)
    any_viol = np.mean((soc < 0.0) | (soc > 100.0) | (soh < 0.0) | (soh > 105.0) | (rul < 0.0))
    return {
        "soc_violation_rate": float(soc_viol),
        "soh_violation_rate": float(soh_viol),
        "rul_violation_rate": float(rul_viol),
        "any_violation_rate": float(any_viol),
    }
