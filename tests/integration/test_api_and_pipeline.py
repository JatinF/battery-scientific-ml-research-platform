"""Integration tests for FastAPI endpoints and end-to-end schema validation."""

from fastapi.testclient import TestClient

from api.main import app
from battery_ml.ingestion.schema_validation import validate_records
from battery_ml.physics.pybamm_adapter import generate_physics_simulated_dataset


def test_api_health_predict_ecm_and_literature():
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model"] == "BatteryFusion"

    pred = client.post(
        "/predict/batteryfusion",
        json={
            "x_seq": [[0.1] * 12 for _ in range(8)],
            "conditions": [24.0, 1.0, 2.0, 0.1],
            "physics_params": [0.045, 0.028, 0.017, 3.7, 26.0],
        },
    )
    assert pred.status_code == 200
    body = pred.json()
    assert 0.0 <= body["soc_pct"] <= 100.0
    assert 0.0 <= body["soh_pct"] <= 105.0

    ecm = client.post("/physics/ecm", json={"chemistry": "LFP/Graphite", "c_rate": 1.0, "n_points": 15})
    assert ecm.status_code == 200
    assert len(ecm.json()["voltage_v"]) == 15

    lit = client.get("/literature/search", params={"q": "PyBaMM"})
    assert lit.status_code == 200
    assert len(lit.json()["results"]) >= 1


def test_simulated_records_pass_schema_validation():
    recs = generate_physics_simulated_dataset(n_cells=4, n_cycles=10, seed=3)
    report = validate_records(recs)
    assert report["valid"] is True
    assert report["n_cells"] == 4
