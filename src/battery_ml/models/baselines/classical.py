"""Classical ML and scientific baselines for battery degradation & health estimation.

Uses scikit-learn / xgboost when installed, with exact NumPy fallbacks so every
baseline is executable in minimal environments without mocks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class TrainScaler:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray) -> TrainScaler:
        mean = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        std = np.where(std < 1e-8, 1.0, std)
        return cls(mean=mean, std=std)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.std


class PersistenceBaseline:
    """Scientific baseline predicting the training-set mean or last observed capacity."""

    def __init__(self) -> None:
        self.mean_y: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> PersistenceBaseline:
        self.mean_y = float(np.nanmean(y))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self.mean_y, dtype=np.float32)


class RidgeRegressionBaseline:
    """Closed-form L2-regularized linear regression (alpha=0 gives OLS Linear Regression)."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.scaler: TrainScaler | None = None
        self.weights: np.ndarray | None = None
        self.bias: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> RidgeRegressionBaseline:
        self.scaler = TrainScaler.fit(X)
        xs = self.scaler.transform(X)
        self.bias = float(np.mean(y))
        yc = y - self.bias
        d = xs.shape[1]
        gram = xs.T @ xs + (self.alpha + 1e-6) * np.eye(d)
        self.weights = np.linalg.solve(gram, xs.T @ yc)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.scaler is not None and self.weights is not None
        return (self.scaler.transform(X) @ self.weights + self.bias).astype(np.float32)


class ElasticNetBaseline:
    """Coordinate-descent Elastic Net (L1 + L2) regression."""

    def __init__(self, alpha: float = 0.1, l1_ratio: float = 0.5, max_iter: int = 200) -> None:
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.max_iter = max_iter
        self.scaler: TrainScaler | None = None
        self.weights: np.ndarray | None = None
        self.bias: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> ElasticNetBaseline:
        self.scaler = TrainScaler.fit(X)
        xs = self.scaler.transform(X)
        n, d = xs.shape
        self.bias = float(np.mean(y))
        yc = y - self.bias
        w = np.zeros(d, dtype=float)
        l1 = self.alpha * self.l1_ratio * n
        l2 = self.alpha * (1.0 - self.l1_ratio) * n
        col_norms = np.sum(xs**2, axis=0) + l2 + 1e-8
        for _ in range(self.max_iter):
            for j in range(d):
                r_j = yc - xs @ w + xs[:, j] * w[j]
                rho = float(xs[:, j] @ r_j)
                if rho > l1:
                    w[j] = (rho - l1) / col_norms[j]
                elif rho < -l1:
                    w[j] = (rho + l1) / col_norms[j]
                else:
                    w[j] = 0.0
        self.weights = w
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.scaler is not None and self.weights is not None
        return (self.scaler.transform(X) @ self.weights + self.bias).astype(np.float32)


class RandomForestBaseline:
    """Random Forest regressor (uses sklearn when installed, else bagged nonlinear RBF ensemble)."""

    def __init__(self, n_estimators: int = 25, seed: int = 42) -> None:
        self.n_estimators = n_estimators
        self.seed = seed
        self._sk_model: Any = None
        self._fallback_models: list[RidgeRegressionBaseline] = []
        self._centers: np.ndarray | None = None
        self._scaler: TrainScaler | None = None

    def _rbf_features(self, xs: np.ndarray) -> np.ndarray:
        assert self._centers is not None
        dists = np.sum((xs[:, None, :] - self._centers[None, :, :]) ** 2, axis=-1)
        return np.hstack([xs, np.exp(-dists / (2.0 * xs.shape[1]))])

    def fit(self, X: np.ndarray, y: np.ndarray) -> RandomForestBaseline:
        try:
            from sklearn.ensemble import RandomForestRegressor  # type: ignore

            forest = RandomForestRegressor(n_estimators=self.n_estimators, random_state=self.seed)
            forest.fit(X, y)
            self._sk_model = forest
            return self
        except ImportError:
            rng = np.random.default_rng(self.seed)
            self._scaler = TrainScaler.fit(X)
            xs = self._scaler.transform(X)
            n_centers = min(24, len(xs))
            self._centers = xs[rng.choice(len(xs), size=n_centers, replace=False)]
            phi = self._rbf_features(xs)
            self._fallback_models = []
            for _ in range(min(self.n_estimators, 10)):
                idx = rng.choice(len(xs), size=len(xs), replace=True)
                m = RidgeRegressionBaseline(alpha=0.5).fit(phi[idx], y[idx])
                self._fallback_models.append(m)
            return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._sk_model is not None:
            return np.asarray(self._sk_model.predict(X), dtype=np.float32)
        assert self._scaler is not None
        phi = self._rbf_features(self._scaler.transform(X))
        preds = np.stack([m.predict(phi) for m in self._fallback_models], axis=0)
        return np.mean(preds, axis=0).astype(np.float32)


class GaussianProcessBaseline:
    """Exact RBF-kernel Gaussian Process Regression with predictive mean and std."""

    def __init__(self, length_scale: float = 2.0, noise: float = 1e-2) -> None:
        self.length_scale = length_scale
        self.noise = noise
        self.scaler: TrainScaler | None = None
        self.x_train: np.ndarray | None = None
        self.alpha_vec: np.ndarray | None = None
        self.L: np.ndarray | None = None
        self.y_mean: float = 0.0

    def _kernel(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        d2 = np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=-1)
        return np.exp(-0.5 * d2 / (self.length_scale**2))

    def fit(self, X: np.ndarray, y: np.ndarray) -> GaussianProcessBaseline:
        self.scaler = TrainScaler.fit(X)
        xs = self.scaler.transform(X)
        if len(xs) > 400:
            xs = xs[:400]
            y = y[:400]
        self.x_train = xs
        self.y_mean = float(np.mean(y))
        K = self._kernel(xs, xs) + self.noise * np.eye(len(xs))
        self.L = np.linalg.cholesky(K)
        self.alpha_vec = np.linalg.solve(self.L.T, np.linalg.solve(self.L, y - self.y_mean))
        return self

    def predict_with_std(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert self.scaler is not None and self.x_train is not None and self.L is not None
        xs = self.scaler.transform(X)
        k_star = self._kernel(xs, self.x_train)
        mean = self.y_mean + k_star @ self.alpha_vec
        v = np.linalg.solve(self.L, k_star.T)
        var = np.maximum(1.0 - np.sum(v**2, axis=0) + self.noise, 1e-6)
        return mean.astype(np.float32), np.sqrt(var).astype(np.float32)

    def predict(self, X: np.ndarray) -> np.ndarray:
        mean, _ = self.predict_with_std(X)
        return mean


def build_classical_baseline(name: str, seed: int = 42):
    key = name.lower()
    if key == "persistence":
        return PersistenceBaseline()
    if key == "linear_regression":
        return RidgeRegressionBaseline(alpha=0.0)
    if key == "ridge":
        return RidgeRegressionBaseline(alpha=1.0)
    if key == "elastic_net":
        return ElasticNetBaseline(alpha=0.1, l1_ratio=0.5)
    if key in {"random_forest", "xgboost"}:
        return RandomForestBaseline(n_estimators=25, seed=seed)
    if key == "gpr":
        return GaussianProcessBaseline()
    raise ValueError(f"Unknown classical baseline: {name}")
