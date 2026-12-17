"""Scientific correctness tests for electrochemical, thermal, and physics-loss equations."""

import numpy as np
import pytest
import torch

from battery_ml.config import PhysicsLossConfig
from battery_ml.physics.charge_conservation import coulomb_count_soc
from battery_ml.physics.constraints import PhysicsInformedLoss, compute_physics_violation_rate
from battery_ml.physics.degradation import recovery_aware_degradation_loss
from battery_ml.physics.equivalent_circuit import CHEMISTRY_PROFILES, simulate_thevenin_ecm
from battery_ml.physics.thermal_dynamics import simulate_lumped_thermal


def test_coulomb_counting_positive_discharge_convention():
    # 2.0 A discharge for 1800 s on a 2.0 Ah cell => 50% SOC drop
    t = np.linspace(0.0, 1800.0, 181)
    i = np.full_like(t, 2.0)
    soc = coulomb_count_soc(i, t, capacity_ah=2.0, soc_init=1.0)
    assert soc[0] == pytest.approx(1.0, abs=1e-6)
    assert soc[-1] == pytest.approx(0.5, abs=1e-2)
    assert np.all(np.diff(soc) <= 1e-9)


def test_thevenin_ecm_voltage_drops_under_discharge():
    profile = CHEMISTRY_PROFILES["LCO/Graphite"]
    t = np.linspace(0.0, 1800.0, 60)
    i = np.full_like(t, 2.0)
    sim = simulate_thevenin_ecm(i, t, profile, soc_init=1.0, soh_frac=1.0)
    assert sim["voltage_v"][0] < sim["ocv_v"][0]
    assert sim["voltage_v"][-1] < sim["voltage_v"][0]


def test_lumped_thermal_heats_under_load():
    t = np.linspace(0.0, 600.0, 61)
    i = np.full_like(t, 3.0)
    temp = simulate_lumped_thermal(i, t, r_int_ohm=0.05, ambient_temp_c=25.0)
    assert temp[0] == pytest.approx(25.0)
    assert temp[-1] > 25.0


def test_recovery_aware_degradation_allows_small_ripple():
    # Small +0.8 pp recovery should incur zero penalty when tolerance is 1.5 pp
    small_ripple = torch.tensor([[95.0, 94.5, 95.3, 94.0]])
    assert float(recovery_aware_degradation_loss(small_ripple, 1.5).item()) == pytest.approx(0.0)
    # Unphysical +5.0 pp jump must incur positive penalty
    big_jump = torch.tensor([[90.0, 95.0, 94.0]])
    assert float(recovery_aware_degradation_loss(big_jump, 1.5).item()) > 0.0


def test_physics_informed_loss_penalizes_bound_violations():
    loss_fn = PhysicsInformedLoss(PhysicsLossConfig(enabled=True))
    targets = {"soc": torch.tensor([50.0]), "soh": torch.tensor([90.0]), "rul": torch.tensor([100.0])}
    valid_preds = {"soc": torch.tensor([50.0]), "soh": torch.tensor([90.0]), "rul": torch.tensor([100.0])}
    invalid_preds = {"soc": torch.tensor([130.0]), "soh": torch.tensor([120.0]), "rul": torch.tensor([-20.0])}
    l_valid, _ = loss_fn(valid_preds, targets)
    l_invalid, _ = loss_fn(invalid_preds, targets)
    assert float(l_invalid.item()) > float(l_valid.item())

    viol = compute_physics_violation_rate(np.array([130.0, 50.0]), np.array([90.0, 90.0]), np.array([10.0, 10.0]))
    assert viol["any_violation_rate"] == pytest.approx(0.5)
