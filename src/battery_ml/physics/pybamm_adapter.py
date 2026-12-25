"""PyBaMM Thevenin adapter and physics-simulated dataset generator.

All generated records are explicitly tagged provenance='physics_simulated' so they are
never confused with measured experimental datasets (NASA, CALCE, MATR, HUST).
"""

from __future__ import annotations

import importlib.util
from typing import Any

import numpy as np

from battery_ml.ingestion.schema_validation import BatteryCycleRecord
from battery_ml.physics.degradation import arrhenius_sei_capacity_fade
from battery_ml.physics.equivalent_circuit import CHEMISTRY_PROFILES, simulate_thevenin_ecm
from battery_ml.physics.thermal_dynamics import simulate_lumped_thermal


def pybamm_available() -> bool:
    return importlib.util.find_spec("pybamm") is not None


def run_pybamm_thevenin_discharge(c_rate: float = 1.0, ambient_temp_c: float = 25.0) -> dict[str, Any]:
    """Run PyBaMM's classical Thevenin ECM when pybamm is installed, else fallback to local 1-RC ECM."""
    if pybamm_available():
        import pybamm  # type: ignore

        model = pybamm.equivalent_circuit.Thevenin()
        params = model.default_parameter_values
        params["Ambient temperature [K]"] = ambient_temp_c + 273.15
        sim = pybamm.Simulation(model, parameter_values=params)
        sol = sim.solve([0, 3600 / max(c_rate, 0.2)])
        return {
            "time_s": np.asarray(sol["Time [s]"].entries, dtype=float),
            "voltage_v": np.asarray(sol["Voltage [V]"].entries, dtype=float),
            "current_a": np.asarray(sol["Current [A]"].entries, dtype=float),
            "backend": "pybamm_thevenin",
        }

    profile = CHEMISTRY_PROFILES["LCO/Graphite"]
    time_s = np.linspace(0.0, 3600.0 / max(c_rate, 0.2), 40)
    current_a = np.full_like(time_s, c_rate * profile.nominal_capacity_ah)
    sim = simulate_thevenin_ecm(current_a, time_s, profile, soc_init=1.0, soh_frac=1.0)
    return {
        "time_s": time_s,
        "voltage_v": sim["voltage_v"],
        "current_a": current_a,
        "backend": "local_1rc_thevenin_ecm",
    }


def generate_physics_simulated_dataset(
    n_cells: int = 8,
    n_cycles: int = 45,
    chemistry: str = "LCO/Graphite",
    dataset_name: str = "pybamm_thevenin_sim",
    seed: int = 42,
    eol_soh_pct: float = 80.0,
) -> list[BatteryCycleRecord]:
    """Generate physics-guided ECM + lumped-thermal aging trajectories.

    Explicitly labeled provenance='physics_simulated'. Includes realistic temperature
    variation, minor capacity recovery ripples, and resistance growth.
    """
    rng = np.random.default_rng(seed)
    profile = CHEMISTRY_PROFILES.get(chemistry, CHEMISTRY_PROFILES["LCO/Graphite"])
    records: list[BatteryCycleRecord] = []

    for cell_idx in range(n_cells):
        cell_id = f"{dataset_name.upper()}_C{cell_idx + 1:02d}"
        ambient_c = float(rng.choice([15.0, 24.0, 35.0]))
        c_rate = float(rng.choice([0.75, 1.0, 1.5]))
        base_fade = float(rng.uniform(0.0022, 0.0042))
        cycles = np.arange(1, n_cycles + 1)
        retention = arrhenius_sei_capacity_fade(
            cycles, ambient_temp_c=ambient_c, c_rate=c_rate, base_fade_rate=base_fade
        )
        # Small physical relaxation recovery ripples + sensor noise
        recovery = 0.004 * np.sin(cycles / 5.0 + cell_idx)
        retention = np.clip(retention + recovery + rng.normal(0.0, 0.002, size=n_cycles), 0.55, 1.0)
        soh_series = retention * 100.0
        eol_hits = np.where(soh_series <= eol_soh_pct)[0]
        eol_cycle = int(cycles[eol_hits[0]]) if len(eol_hits) > 0 else None

        for idx, cyc in enumerate(cycles):
            soh_frac = float(retention[idx])
            cap_ah = profile.nominal_capacity_ah * soh_frac
            duration_s = 3600.0 * soh_frac / max(c_rate, 0.2)
            time_s = np.linspace(0.0, duration_s, 24)
            current_a = np.full_like(time_s, c_rate * profile.nominal_capacity_ah)
            ecm = simulate_thevenin_ecm(current_a, time_s, profile, soc_init=1.0, soh_frac=soh_frac)
            r0_eff = float(ecm["r0_eff_ohm"][0])
            temp_c = simulate_lumped_thermal(
                current_a, time_s, r_int_ohm=r0_eff, ambient_temp_c=ambient_c
            )
            voltage_v = np.clip(ecm["voltage_v"] + rng.normal(0.0, 0.005, size=len(time_s)), 2.0, 4.35)
            rul = float(max(eol_cycle - int(cyc), 0)) if eol_cycle is not None else None

            records.append(
                BatteryCycleRecord(
                    dataset_name=dataset_name,
                    cell_id=cell_id,
                    cycle_index=int(cyc),
                    chemistry=chemistry,
                    provenance="physics_simulated",
                    nominal_capacity_ah=profile.nominal_capacity_ah,
                    discharge_capacity_ah=float(cap_ah),
                    soh_pct=float(soh_frac * 100.0),
                    soc_pct=float(ecm["soc_frac"][-1] * 100.0),
                    rul_cycles=rul,
                    is_right_censored=eol_cycle is None,
                    ambient_temp_c=ambient_c,
                    c_rate=c_rate,
                    internal_resistance_ohm=r0_eff,
                    impedance_re_ohm=r0_eff * 0.62,
                    impedance_rct_ohm=r0_eff * 0.38,
                    voltage_v=voltage_v.tolist(),
                    current_a=current_a.tolist(),
                    temperature_c=temp_c.tolist(),
                    time_s=time_s.tolist(),
                )
            )
    return records
