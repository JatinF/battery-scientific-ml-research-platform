"""CALCE Battery Research Group dataset adapter (CS2/CX2 cycling and dynamic profiles)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from battery_ml.ingestion.schema_validation import BatteryCycleRecord

CALCE_DOWNLOAD_INSTRUCTIONS = """
CALCE Battery Research Group Dataset (CS2 / CX2):
  Source: https://calce.umd.edu/battery-data
  Export Excel sheets to CSV with columns:
  cycle_index, time_s, voltage_v, current_a, temperature_c, discharge_capacity_ah
  and place under data/raw/calce/
""".strip()


def load_calce_csv(
    path: str | Path,
    cell_id: str,
    nominal_capacity_ah: float = 1.1,
    eol_soh_pct: float = 80.0,
) -> list[BatteryCycleRecord]:
    grouped: dict[int, list[dict[str, float]]] = {}
    with Path(path).open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            cyc = int(float(row["cycle_index"]))
            grouped.setdefault(cyc, []).append(
                {
                    "time_s": float(row["time_s"]),
                    "voltage_v": float(row["voltage_v"]),
                    "current_a": float(row["current_a"]),
                    "temperature_c": float(row.get("temperature_c", 25.0)),
                    "capacity_ah": float(row.get("discharge_capacity_ah", nominal_capacity_ah)),
                    "r_ohm": float(row.get("internal_resistance_ohm", 0.06)),
                }
            )

    sorted_cycles = sorted(grouped.keys())
    eol_cycle = next(
        (
            c
            for c in sorted_cycles
            if (grouped[c][-1]["capacity_ah"] / nominal_capacity_ah) * 100.0 <= eol_soh_pct
        ),
        None,
    )
    records: list[BatteryCycleRecord] = []
    for cyc in sorted_cycles:
        pts = grouped[cyc]
        cap = pts[-1]["capacity_ah"]
        soh = float(np.clip((cap / nominal_capacity_ah) * 100.0, 0.0, 120.0))
        cur = [p["current_a"] for p in pts]
        records.append(
            BatteryCycleRecord(
                dataset_name="calce",
                cell_id=cell_id,
                cycle_index=cyc,
                chemistry="LCO/Graphite (CS2)",
                provenance="measured_experimental",
                nominal_capacity_ah=nominal_capacity_ah,
                discharge_capacity_ah=cap,
                soh_pct=soh,
                soc_pct=100.0,
                rul_cycles=float(max(eol_cycle - cyc, 0)) if eol_cycle is not None else None,
                is_right_censored=eol_cycle is None,
                ambient_temp_c=25.0,
                c_rate=max(float(np.mean(np.abs(cur))) / nominal_capacity_ah, 0.05),
                internal_resistance_ohm=pts[0]["r_ohm"],
                voltage_v=[p["voltage_v"] for p in pts],
                current_a=cur,
                temperature_c=[p["temperature_c"] for p in pts],
                time_s=[p["time_s"] for p in pts],
            )
        )
    return records
