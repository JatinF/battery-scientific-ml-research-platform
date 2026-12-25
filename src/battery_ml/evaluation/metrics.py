"""Scientific evaluation metrics, uncertainty calibration, bootstrap CI, and latency."""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    if not np.any(mask):
        return {"mae": float("nan"), "rmse": float("nan"), "r2": float("nan")}
    yt, yp = yt[mask], yp[mask]
    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    return {"mae": mae, "rmse": rmse, "r2": float(r2)}


def uncertainty_metrics(
    y_true: np.ndarray,
    y_mean: np.ndarray,
    y_std: np.ndarray,
    z_score: float = 1.64485,
) -> dict[str, float]:
    """Evaluate 90% prediction interval coverage, mean width, and calibration error."""
    yt = np.asarray(y_true, dtype=float)
    ym = np.asarray(y_mean, dtype=float)
    ys = np.maximum(np.asarray(y_std, dtype=float), 1e-6)
    lower = ym - z_score * ys
    upper = ym + z_score * ys
    coverage = float(np.mean((yt >= lower) & (yt <= upper)))
    width = float(np.mean(upper - lower))
    cal_err = abs(coverage - 0.90)
    return {
        "coverage_90": coverage,
        "interval_width_90": width,
        "calibration_error": float(cal_err),
    }


def anomaly_metrics(y_true_binary: np.ndarray, y_pred_binary: np.ndarray) -> dict[str, float]:
    yt = np.asarray(y_true_binary, dtype=bool)
    yp = np.asarray(y_pred_binary, dtype=bool)
    tp = int(np.sum(yt & yp))
    fp = int(np.sum((~yt) & yp))
    fn = int(np.sum(yt & (~yp)))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-12)
    return {"precision": float(prec), "recall": float(rec), "f1": float(f1)}


def bootstrap_confidence_interval(
    values: np.ndarray,
    n_bootstrap: int = 300,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = [float(np.mean(rng.choice(arr, size=len(arr), replace=True))) for _ in range(n_bootstrap)]
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return lo, hi


def measure_inference_latency_ms(fn: Callable[[], object], n_runs: int = 30) -> dict[str, float]:
    fn()  # warmup
    times_ms = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=float)
    return {
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
    }
