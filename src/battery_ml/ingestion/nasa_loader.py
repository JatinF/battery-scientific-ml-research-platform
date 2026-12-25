"""NASA PCoE Battery Aging and Randomized Usage dataset ingestion."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from battery_ml.ingestion.schema_validation import (
    BatteryCycleRecord,
    DatasetManifest,
    compute_file_sha256,
)

NASA_DOWNLOAD_INSTRUCTIONS = """
NASA PCoE Battery Aging Dataset (B0005, B0006, B0007, B0018):
  Source: https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip
  Place extracted .mat or converted .csv/.json files under data/raw/nasa_aging/

NASA Randomized Battery Usage Dataset:
  Source: https://phm-datasets.s3.amazonaws.com/NASA/11.+Randomized+Battery+Usage+Data+Set.zip
  Place extracted files under data/raw/nasa_randomized/
""".strip()


def load_nasa_json(path: str | Path, dataset_name: str = "nasa_aging") -> list[BatteryCycleRecord]:
    """Load preprocessed NASA cycle records from JSON."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [BatteryCycleRecord(**item) for item in raw]


def load_nasa_csv(
    path: str | Path,
    cell_id: str,
    dataset_name: str = "nasa_aging",
    nominal_capacity_ah: float = 2.0,
    eol_soh_pct: float = 70.0,
) -> list[BatteryCycleRecord]:
    """Load cycle-level or time-series NASA CSV exports into canonical records."""
    grouped: dict[int, list[dict[str, float]]] = {}
    with Path(path).open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            cyc = int(float(row["cycle_index"]))
            grouped.setdefault(cyc, []).append(
                {
                    "time_s": float(row["time_s"]),
                    "voltage_v": float(row["voltage_v"]),
                    "current_a": float(row["current_a"]),
                    "temperature_c": float(row["temperature_c"]),
                    "capacity_ah": float(row.get("discharge_capacity_ah", nominal_capacity_ah)),
                    "r_ohm": float(row.get("internal_resistance_ohm", 0.045)),
                    "ambient_c": float(row.get("ambient_temp_c", 24.0)),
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
        c_rate = max(float(np.mean(np.abs(cur))) / nominal_capacity_ah, 0.05)
        rul = float(max(eol_cycle - cyc, 0)) if eol_cycle is not None else None
        records.append(
            BatteryCycleRecord(
                dataset_name=dataset_name,
                cell_id=cell_id,
                cycle_index=cyc,
                chemistry="LCO/Graphite",
                provenance="measured_experimental",
                nominal_capacity_ah=nominal_capacity_ah,
                discharge_capacity_ah=cap,
                soh_pct=soh,
                soc_pct=100.0,
                rul_cycles=rul,
                is_right_censored=eol_cycle is None,
                ambient_temp_c=pts[0]["ambient_c"],
                c_rate=c_rate,
                internal_resistance_ohm=pts[0]["r_ohm"],
                voltage_v=[p["voltage_v"] for p in pts],
                current_a=cur,
                temperature_c=[p["temperature_c"] for p in pts],
                time_s=[p["time_s"] for p in pts],
            )
        )
    return records


def load_nasa_mat(
    path: str | Path,
    cell_id: str | None = None,
    nominal_capacity_ah: float = 2.0,
    eol_soh_pct: float = 70.0,
) -> list[BatteryCycleRecord]:
    """Load raw NASA PCoE .mat files when scipy is installed."""
    try:
        from scipy.io import loadmat  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "scipy is required to parse raw NASA .mat files. Install with `pip install -e '.[science]'`."
        ) from exc

    mat_path = Path(path)
    mat = loadmat(mat_path)
    key = cell_id or mat_path.stem
    cycles_struct = mat[key][0, 0]["cycle"][0]

    raw_discharge: list[tuple[int, dict]] = []
    cyc_idx = 0
    for entry in cycles_struct:
        op_type = str(entry["type"][0])
        if op_type != "discharge":
            continue
        cyc_idx += 1
        data = entry["data"][0, 0]
        cap = float(data["Capacity"][0, 0])
        raw_discharge.append(
            (
                cyc_idx,
                {
                    "voltage_v": np.asarray(data["Voltage_measured"][0], dtype=float).tolist(),
                    "current_a": (-np.asarray(data["Current_measured"][0], dtype=float)).tolist(),
                    "temperature_c": np.asarray(data["Temperature_measured"][0], dtype=float).tolist(),
                    "time_s": np.asarray(data["Time"][0], dtype=float).tolist(),
                    "capacity_ah": cap,
                    "ambient_c": float(entry["ambient_temperature"][0, 0]),
                },
            )
        )

    eol_cycle = next(
        (c for c, d in raw_discharge if (d["capacity_ah"] / nominal_capacity_ah) * 100.0 <= eol_soh_pct),
        None,
    )
    records: list[BatteryCycleRecord] = []
    for cyc, d in raw_discharge:
        soh = float(np.clip((d["capacity_ah"] / nominal_capacity_ah) * 100.0, 0.0, 120.0))
        c_rate = max(float(np.mean(np.abs(d["current_a"]))) / nominal_capacity_ah, 0.05)
        records.append(
            BatteryCycleRecord(
                dataset_name="nasa_aging",
                cell_id=key,
                cycle_index=cyc,
                chemistry="LCO/Graphite",
                provenance="measured_experimental",
                nominal_capacity_ah=nominal_capacity_ah,
                discharge_capacity_ah=d["capacity_ah"],
                soh_pct=soh,
                soc_pct=100.0,
                rul_cycles=float(max(eol_cycle - cyc, 0)) if eol_cycle is not None else None,
                is_right_censored=eol_cycle is None,
                ambient_temp_c=d["ambient_c"],
                c_rate=c_rate,
                voltage_v=d["voltage_v"],
                current_a=d["current_a"],
                temperature_c=d["temperature_c"],
                time_s=d["time_s"],
            )
        )
    return records


def build_nasa_manifest(records: Iterable[BatteryCycleRecord], source_file: str | Path | None = None) -> DatasetManifest:
    rec_list = list(records)
    cells = sorted({r.cell_id for r in rec_list})
    return DatasetManifest(
        dataset_name="nasa_aging",
        source_url="https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip",
        provenance=rec_list[0].provenance if rec_list else "measured_experimental",
        chemistry="LCO/Graphite (18650)",
        n_cells=len(cells),
        n_cycles=len(rec_list),
        sha256=compute_file_sha256(source_file) if source_file and Path(source_file).exists() else "",
        cell_ids=cells,
    )
