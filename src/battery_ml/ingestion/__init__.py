"""Ingestion adapters for NASA, CALCE, MATR/HUST, and canonical schema validation."""

from battery_ml.ingestion.calce_loader import CALCE_DOWNLOAD_INSTRUCTIONS, load_calce_csv
from battery_ml.ingestion.matr_loader import MATR_DOWNLOAD_INSTRUCTIONS, load_matr_json
from battery_ml.ingestion.nasa_loader import (
    NASA_DOWNLOAD_INSTRUCTIONS,
    build_nasa_manifest,
    load_nasa_csv,
    load_nasa_json,
    load_nasa_mat,
)
from battery_ml.ingestion.schema_validation import (
    BatteryCycleRecord,
    DataProvenanceKind,
    DatasetManifest,
    compute_file_sha256,
    save_manifest,
    validate_records,
)

__all__ = [
    "BatteryCycleRecord",
    "CALCE_DOWNLOAD_INSTRUCTIONS",
    "DataProvenanceKind",
    "DatasetManifest",
    "MATR_DOWNLOAD_INSTRUCTIONS",
    "NASA_DOWNLOAD_INSTRUCTIONS",
    "build_nasa_manifest",
    "compute_file_sha256",
    "load_calce_csv",
    "load_matr_json",
    "load_nasa_csv",
    "load_nasa_json",
    "load_nasa_mat",
    "save_manifest",
    "validate_records",
]
