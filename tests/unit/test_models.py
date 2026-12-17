"""Unit tests for BatteryFusion, deep models, classical baselines, and explainability."""

import numpy as np
import torch

from battery_ml.config import BatteryFusionConfig
from battery_ml.explainability.attribution import integrated_gradients_batteryfusion
from battery_ml.models.baselines.classical import build_classical_baseline
from battery_ml.models.batteryfusion import BatteryFusion
from battery_ml.models.gru import BatteryGRU
from battery_ml.models.lstm import BatteryLSTM
from battery_ml.models.pinn import BatteryPINN
from battery_ml.models.self_supervised import MaskedTimeSeriesTransformer
from battery_ml.models.tcn import BatteryTCN
from battery_ml.models.transformer import TemporalTransformer, TransformerAutoencoder


def test_batteryfusion_forward_and_ablation_toggles():
    x = torch.randn(4, 8, 12)
    c = torch.randn(4, 4)
    p = torch.randn(4, 5)
    for overrides in [
        {},
        {"use_attention": False},
        {"use_physics_encoder": False},
        {"use_cross_attention": False},
        {"use_physics_residual": False},
        {"use_uncertainty": False},
    ]:
        model = BatteryFusion(BatteryFusionConfig(**overrides))
        out = model(x, c, p)
        assert out["soh"].shape == (4,)
        assert out["soc"].shape == (4,)
        assert out["rul"].shape == (4,)
        assert out["capacity"].shape == (4,)
        if overrides.get("use_uncertainty", True):
            assert "soh_std" in out
        else:
            assert "soh_std" not in out


def test_sequence_and_ssl_models_shapes():
    x = torch.randn(3, 8, 12)
    for m in [BatteryLSTM(), BatteryGRU(), BatteryTCN(), TemporalTransformer(), BatteryPINN()]:
        out = m(x)
        assert set(out.keys()) >= {"soc", "soh", "rul"}
        assert out["soh"].shape == (3,)

    ae = TransformerAutoencoder()
    scores = ae.anomaly_score(x)
    assert scores.shape == (3,)
    assert torch.all(scores >= 0.0)

    ssl = MaskedTimeSeriesTransformer()
    recon, loss = ssl(x)
    assert recon.shape == x.shape
    assert float(loss.item()) >= 0.0


def test_classical_baselines_fit_predict():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 6)).astype(np.float32)
    y = (100.0 - 2.0 * X[:, 0] + 0.5 * X[:, 1]).astype(np.float32)
    for name in ["persistence", "linear_regression", "ridge", "elastic_net", "random_forest", "gpr"]:
        m = build_classical_baseline(name, seed=42).fit(X[:30], y[:30])
        pred = m.predict(X[30:])
        assert pred.shape == (10,)
        assert np.all(np.isfinite(pred))


def test_integrated_gradients_shape():
    model = BatteryFusion(BatteryFusionConfig())
    ig = integrated_gradients_batteryfusion(
        model, torch.randn(2, 6, 12), torch.randn(2, 4), torch.randn(2, 5), steps=4
    )
    assert ig.shape == (12,)
    assert np.all(np.isfinite(ig))
