"""Severson / MATR and HUST fast-charging LFP dataset adapters."""

from __future__ import annotations

import json
from pathlib import Path

from battery_ml.ingestion.schema_validation import BatteryCycleRecord

MATR_DOWNLOAD_INSTRUCTIONS = """
Severson / MATR Fast-Charging Dataset (A123 LFP 18650):
  Source: https://data.matr.io/1/projects/5c48dd2bc625d700019f3204
HUST Battery Dataset:
  Source: https://data.mendeley.com/datasets/nsc7hnsg4s/2
Microsoft BatteryML Reference Benchmarks:
  Source: https://github.com/microsoft/BatteryML
""".strip()


def load_matr_json(path: str | Path, dataset_name: str = "matr_severson") -> list[BatteryCycleRecord]:
    """Load preprocessed MATR/Severson or HUST JSON records into canonical schema."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    records: list[BatteryCycleRecord] = []
    for item in raw:
        item.setdefault("dataset_name", dataset_name)
        item.setdefault("chemistry", "LFP/Graphite")
        records.append(BatteryCycleRecord(**item))
    return records
