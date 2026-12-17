"""Leakage-free battery-cell-level data splitting utilities."""

from __future__ import annotations

import numpy as np


def cell_level_holdout_split(
    cell_ids: np.ndarray,
    val_fraction: float = 0.2,
    test_fraction: float = 0.25,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split indices strictly by battery cell_id so no cell spans train/val/test."""
    unique_cells = np.unique(cell_ids)
    if len(unique_cells) < 3:
        raise ValueError("cell_level_holdout_split requires at least 3 distinct battery cells")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(unique_cells)

    n_test = max(1, int(round(len(perm) * test_fraction)))
    n_val = max(1, int(round(len(perm) * val_fraction)))
    if n_test + n_val >= len(perm):
        n_val = 1
        n_test = 1

    test_cells = set(perm[:n_test].tolist())
    val_cells = set(perm[n_test : n_test + n_val].tolist())
    train_cells = set(perm[n_test + n_val :].tolist())

    train_idx = np.where(np.isin(cell_ids, list(train_cells)))[0]
    val_idx = np.where(np.isin(cell_ids, list(val_cells)))[0]
    test_idx = np.where(np.isin(cell_ids, list(test_cells)))[0]
    return train_idx, val_idx, test_idx


def assert_no_cell_leakage(
    cell_ids: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
) -> None:
    """Raise AssertionError if any battery cell appears in more than one split."""
    tr = set(cell_ids[train_idx].tolist())
    va = set(cell_ids[val_idx].tolist())
    te = set(cell_ids[test_idx].tolist())
    if tr & va or tr & te or va & te:
        raise AssertionError(
            f"Data leakage detected across cell splits: tr&va={tr & va}, tr&te={tr & te}, va&te={va & te}"
        )
