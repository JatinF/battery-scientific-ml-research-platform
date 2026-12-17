"""Regression tests ensuring deterministic training convergence and reproducible outputs."""

import numpy as np

from battery_ml.config import BatteryFusionConfig, PhysicsLossConfig, TrainingConfig
from battery_ml.evaluation.splits import cell_level_holdout_split
from battery_ml.features.temporal import build_causal_feature_table, build_causal_sequences
from battery_ml.models.batteryfusion import BatteryFusion
from battery_ml.physics.pybamm_adapter import generate_physics_simulated_dataset
from battery_ml.training.trainer import set_deterministic_seed, train_torch_model


def test_batteryfusion_training_converges_deterministically():
    recs = generate_physics_simulated_dataset(n_cells=6, n_cycles=15, seed=42)
    tab = build_causal_feature_table(recs)
    seq = build_causal_sequences(tab, seq_len=6)
    tr, va, _ = cell_level_holdout_split(seq["cell_ids"], seed=42)

    set_deterministic_seed(42)
    m1, _, h1 = train_torch_model(
        BatteryFusion(BatteryFusionConfig()),
        seq,
        tr,
        va,
        TrainingConfig(epochs=4, batch_size=16),
        PhysicsLossConfig(enabled=True),
        uses_multimodal_inputs=True,
        seed=42,
    )
    set_deterministic_seed(42)
    m2, _, h2 = train_torch_model(
        BatteryFusion(BatteryFusionConfig()),
        seq,
        tr,
        va,
        TrainingConfig(epochs=4, batch_size=16),
        PhysicsLossConfig(enabled=True),
        uses_multimodal_inputs=True,
        seed=42,
    )
    np.testing.assert_allclose(h1["train_loss"], h2["train_loss"], rtol=1e-5, atol=1e-5)
    assert h1["train_loss"][-1] < h1["train_loss"][0]
