"""Physics-informed electrochemical, thermal, and degradation models."""

from battery_ml.physics.charge_conservation import charge_conservation_residual, coulomb_count_soc
from battery_ml.physics.constraints import (
    PhysicsInformedLoss,
    boundary_violation_loss,
    compute_physics_violation_rate,
)
from battery_ml.physics.degradation import (
    arrhenius_sei_capacity_fade,
    compute_soh_pct,
    recovery_aware_degradation_loss,
)
from battery_ml.physics.equivalent_circuit import (
    CHEMISTRY_PROFILES,
    ChemistryECMParams,
    ecm_voltage_residual,
    ocv_from_soc_np,
    ocv_from_soc_torch,
    simulate_thevenin_ecm,
)
from battery_ml.physics.pybamm_adapter import (
    generate_physics_simulated_dataset,
    pybamm_available,
    run_pybamm_thevenin_discharge,
)
from battery_ml.physics.thermal_dynamics import simulate_lumped_thermal

__all__ = [
    "CHEMISTRY_PROFILES",
    "ChemistryECMParams",
    "PhysicsInformedLoss",
    "arrhenius_sei_capacity_fade",
    "boundary_violation_loss",
    "charge_conservation_residual",
    "compute_physics_violation_rate",
    "compute_soh_pct",
    "coulomb_count_soc",
    "ecm_voltage_residual",
    "generate_physics_simulated_dataset",
    "ocv_from_soc_np",
    "ocv_from_soc_torch",
    "pybamm_available",
    "recovery_aware_degradation_loss",
    "run_pybamm_thevenin_discharge",
    "simulate_lumped_thermal",
    "simulate_thevenin_ecm",
]
