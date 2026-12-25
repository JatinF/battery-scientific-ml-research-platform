"""Hyperparameter optimization via Optuna (when installed) or deterministic grid search."""

from __future__ import annotations

import importlib.util
from collections.abc import Callable


def run_hpo(
    objective_fn: Callable[[dict[str, float]], float],
    search_space: dict[str, list[float]],
    n_trials: int = 8,
) -> dict[str, object]:
    """Minimize objective_fn over search_space using Optuna if available, else grid search."""
    if importlib.util.find_spec("optuna") is not None:
        import optuna  # type: ignore

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="minimize")

        def _optuna_obj(trial):
            params = {k: trial.suggest_categorical(k, v) for k, v in search_space.items()}
            return objective_fn(params)

        study.optimize(_optuna_obj, n_trials=n_trials)
        return {"backend": "optuna", "best_params": study.best_params, "best_value": study.best_value}

    best_val = float("inf")
    best_params: dict[str, float] = {}
    keys = list(search_space.keys())
    trials = 0
    for idx in range(min(n_trials, max(len(v) for v in search_space.values()))):
        params = {k: search_space[k][idx % len(search_space[k])] for k in keys}
        val = objective_fn(params)
        trials += 1
        if val < best_val:
            best_val = val
            best_params = params
    return {"backend": "grid_fallback", "best_params": best_params, "best_value": best_val, "trials": trials}
