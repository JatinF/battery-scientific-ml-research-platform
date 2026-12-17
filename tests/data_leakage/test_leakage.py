"""Data leakage tests: cell-level split isolation and strictly causal feature engineering."""

import numpy as np
import pytest

from battery_ml.evaluation.splits import assert_no_cell_leakage, cell_level_holdout_split
from battery_ml.features.temporal import build_causal_feature_table
from battery_ml.physics.pybamm_adapter import generate_physics_simulated_dataset


def test_cell_level_holdout_has_zero_overlap():
    recs = generate_physics_simulated_dataset(n_cells=6, n_cycles=15, seed=7)
    tab = build_causal_feature_table(recs)
    tr, va, te = cell_level_holdout_split(tab.cell_ids, seed=7)
    assert_no_cell_leakage(tab.cell_ids, tr, va, te)


def test_leakage_detector_catches_contaminated_splits():
    cell_ids = np.array(["C1", "C1", "C2", "C3"])
    with pytest.raises(AssertionError):
        assert_no_cell_leakage(cell_ids, np.array([0, 2]), np.array([1]), np.array([3]))


def test_causal_features_unaffected_by_future_cycles():
    recs = generate_physics_simulated_dataset(n_cells=2, n_cycles=12, seed=11)
    tab_full = build_causal_feature_table(recs)

    # Perturb future cycle (cycle 12) dramatically and verify cycle 5 features are identical
    recs_mod = [r.model_copy(deep=True) for r in recs]
    for r in recs_mod:
        if r.cycle_index == 12:
            r.discharge_capacity_ah = 0.5
            r.soh_pct = 25.0
    tab_mod = build_causal_feature_table(recs_mod)

    mask_c5 = tab_full.cycle_indices == 5
    np.testing.assert_allclose(tab_full.X[mask_c5], tab_mod.X[mask_c5], atol=1e-7)
