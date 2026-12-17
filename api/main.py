"""FastAPI research inference and artifact inspection service."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field

from battery_ml.config import BatteryFusionConfig
from battery_ml.llm.literature_assistant import query_literature
from battery_ml.models.batteryfusion import BatteryFusion
from battery_ml.physics.equivalent_circuit import CHEMISTRY_PROFILES, simulate_thevenin_ecm

app = FastAPI(
    title="Battery Scientific ML Research API",
    version="0.1.0",
    description="Physics-informed battery intelligence API (BatteryFusion + Thevenin ECM).",
)

_MODEL = BatteryFusion(BatteryFusionConfig()).eval()


class PredictRequest(BaseModel):
    x_seq: list[list[float]] = Field(..., description="Shape [T, 12] causal cycle features")
    conditions: list[float] = Field(..., min_length=4, max_length=4)
    physics_params: list[float] = Field(..., min_length=5, max_length=5)


class ECMSimRequest(BaseModel):
    chemistry: str = "LCO/Graphite"
    c_rate: float = Field(default=1.0, gt=0.0, le=10.0)
    soh_frac: float = Field(default=1.0, gt=0.4, le=1.0)
    n_points: int = Field(default=20, ge=5, le=200)


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "model": "BatteryFusion",
        "n_params": _MODEL.count_parameters(),
    }


@app.post("/predict/batteryfusion")
def predict_batteryfusion(req: PredictRequest) -> dict[str, float]:
    x = torch.tensor([req.x_seq], dtype=torch.float32)
    c = torch.tensor([req.conditions], dtype=torch.float32)
    p = torch.tensor([req.physics_params], dtype=torch.float32)
    with torch.no_grad():
        out = _MODEL(x, c, p)
    return {
        "soc_pct": float(out["soc"][0].item()),
        "soh_pct": float(out["soh"][0].item()),
        "rul_cycles": float(out["rul"][0].item()),
        "capacity_ah": float(out["capacity"][0].item()),
        "soh_std": float(out["soh_std"][0].item()) if "soh_std" in out else 0.0,
    }


@app.post("/physics/ecm")
def simulate_ecm(req: ECMSimRequest) -> dict[str, object]:
    profile = CHEMISTRY_PROFILES.get(req.chemistry, CHEMISTRY_PROFILES["LCO/Graphite"])
    t = np.linspace(0.0, 3600.0 / req.c_rate, req.n_points)
    i = np.full_like(t, req.c_rate * profile.nominal_capacity_ah)
    sim = simulate_thevenin_ecm(i, t, profile, soc_init=1.0, soh_frac=req.soh_frac)
    return {
        "chemistry": profile.chemistry,
        "time_s": t.tolist(),
        "voltage_v": sim["voltage_v"].tolist(),
        "soc_frac": sim["soc_frac"].tolist(),
    }


@app.get("/artifacts/benchmarks")
def get_benchmarks() -> dict[str, object]:
    p = Path("artifacts/benchmark_results.json")
    if not p.exists():
        return {"status": "not_executed", "message": "Run `make benchmark` to generate artifacts."}
    return json.loads(p.read_text(encoding="utf-8"))


@app.get("/literature/search")
def search_literature(q: str = "battery") -> dict[str, object]:
    return {"query": q, "results": query_literature(q)}
