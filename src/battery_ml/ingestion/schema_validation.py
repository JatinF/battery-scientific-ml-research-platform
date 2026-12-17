"""Canonical battery cycle schema, physical range validation, and data provenance."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator

DataProvenanceKind = Literal[
    "measured_experimental",
    "physics_simulated",
    "synthetic_benchmark",
]


class BatteryCycleRecord(BaseModel):
    """Single validated battery cycle summary + time-series telemetry.

    Sign convention: positive current (A) denotes discharge; negative denotes charge.
    """

    dataset_name: str
    cell_id: str
    cycle_index: int = Field(ge=1)
    chemistry: str = "LCO/Graphite"
    provenance: DataProvenanceKind = "measured_experimental"
    nominal_capacity_ah: float = Field(gt=0.0)
    discharge_capacity_ah: float = Field(gt=0.0)
    soh_pct: float = Field(ge=0.0, le=120.0)
    soc_pct: float = Field(ge=0.0, le=100.0)
    rul_cycles: float | None = Field(default=None, ge=0.0)
    is_right_censored: bool = False
    ambient_temp_c: float = Field(default=24.0, ge=-40.0, le=85.0)
    c_rate: float = Field(default=1.0, gt=0.0, le=20.0)
    internal_resistance_ohm: float = Field(default=0.045, gt=0.0, le=5.0)
    impedance_re_ohm: float | None = Field(default=None, gt=0.0)
    impedance_rct_ohm: float | None = Field(default=None, gt=0.0)
    voltage_v: list[float] = Field(min_length=4)
    current_a: list[float] = Field(min_length=4)
    temperature_c: list[float] = Field(min_length=4)
    time_s: list[float] = Field(min_length=4)

    @field_validator("voltage_v")
    @classmethod
    def _validate_voltage(cls, values: list[float]) -> list[float]:
        arr = np.asarray(values, dtype=float)
        if not np.all(np.isfinite(arr)):
            raise ValueError("voltage_v contains non-finite values")
        if np.any(arr < 0.5) or np.any(arr > 5.5):
            raise ValueError("voltage_v outside physical Li-ion range [0.5, 5.5] V")
        return values

    @field_validator("temperature_c")
    @classmethod
    def _validate_temperature(cls, values: list[float]) -> list[float]:
        arr = np.asarray(values, dtype=float)
        if not np.all(np.isfinite(arr)):
            raise ValueError("temperature_c contains non-finite values")
        if np.any(arr < -40.0) or np.any(arr > 120.0):
            raise ValueError("temperature_c outside physical range [-40, 120] C")
        return values

    @field_validator("time_s")
    @classmethod
    def _validate_time(cls, values: list[float]) -> list[float]:
        arr = np.asarray(values, dtype=float)
        if not np.all(np.isfinite(arr)):
            raise ValueError("time_s contains non-finite values")
        if np.any(np.diff(arr) < 0):
            raise ValueError("time_s must be non-decreasing")
        return values


@dataclass
class DatasetManifest:
    dataset_name: str
    source_url: str
    provenance: DataProvenanceKind
    chemistry: str
    n_cells: int
    n_cycles: int
    sign_convention: str = "positive_discharge"
    sha256: str = ""
    notes: str = ""
    cell_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "dataset_name": self.dataset_name,
            "source_url": self.source_url,
            "provenance": self.provenance,
            "chemistry": self.chemistry,
            "n_cells": self.n_cells,
            "n_cycles": self.n_cycles,
            "sign_convention": self.sign_convention,
            "sha256": self.sha256,
            "notes": self.notes,
            "cell_ids": self.cell_ids,
        }


def compute_file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_records(records: list[BatteryCycleRecord]) -> dict[str, object]:
    """Validate physical consistency, length alignment, and cycle ordering per cell."""
    errors: list[str] = []
    by_cell: dict[str, list[BatteryCycleRecord]] = {}
    for rec in records:
        if not (
            len(rec.voltage_v)
            == len(rec.current_a)
            == len(rec.temperature_c)
            == len(rec.time_s)
        ):
            errors.append(f"{rec.cell_id} cycle {rec.cycle_index}: mismatched telemetry lengths")
        by_cell.setdefault(rec.cell_id, []).append(rec)

    for cell_id, cell_recs in by_cell.items():
        cycles = [r.cycle_index for r in cell_recs]
        if len(cycles) != len(set(cycles)):
            errors.append(f"{cell_id}: duplicate cycle indices")
        if cycles != sorted(cycles):
            errors.append(f"{cell_id}: cycles not sorted chronologically")

    return {
        "valid": len(errors) == 0,
        "n_records": len(records),
        "n_cells": len(by_cell),
        "errors": errors,
    }


def save_manifest(manifest: DatasetManifest, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest.to_dict(), indent=2), encoding="utf-8")
    return out
