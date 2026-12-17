"""Fold-local Negative Binomial (NB2) regressors for count targets."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.poisson_glm import _validate_features


class NegativeBinomialRegressor:
    """Regularized log-link NB2 regression with train-fold dispersion."""

    def __init__(self, *, alpha: float = 0.1, l2_regularization: float = 1.0, max_iter: int = 100):
        self.alpha = float(alpha)
        self.l2_regularization = float(l2_regularization)
        self.max_iter = int(max_iter)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NegativeBinomialRegressor":
        if not np.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        if not np.isfinite(y).all() or (y < 0).any() or (y != np.floor(y)).any():
            raise ValueError("Negative Binomial targets must be finite non-negative integers")
        mean = float(np.mean(y))
        variance = float(np.var(y, ddof=1)) if len(y) > 1 else mean
        moment_alpha = max((variance - mean) / max(mean * mean, 1e-12), 1e-6)
        self.dispersion_ = float(np.clip(moment_alpha, 1e-6, 10.0))
        initial = np.zeros(X.shape[1], dtype=float)
        initial[0] = np.log(max(mean, 1e-6))
        result = minimize(self._objective, initial, args=(X, y), method="L-BFGS-B", options={"maxiter": self.max_iter})
        if not result.success or not np.isfinite(result.x).all():
            raise RuntimeError(f"Negative Binomial optimization failed: {result.message}")
        self.coef_ = result.x
        return self

    def _objective(self, beta: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
        log_mu = np.clip(X @ beta, -20.0, 20.0)
        mu = np.exp(log_mu)
        inv_alpha = 1.0 / self.dispersion_
        log_prob = (gammaln(y + inv_alpha) - gammaln(inv_alpha) - gammaln(y + 1.0) + inv_alpha * (np.log(inv_alpha) - np.log(inv_alpha + mu)) + y * (log_mu - np.log(inv_alpha + mu)))
        penalty = 0.5 * self.l2_regularization * float(np.dot(beta[1:], beta[1:]))
        return float(-np.sum(log_prob) / max(len(y), 1) + penalty)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "coef_"):
            raise ValueError("Model is not fitted")
        prediction = np.exp(np.clip(X @ self.coef_, -20.0, 20.0))
        if not np.isfinite(prediction).all() or (prediction < 0).any():
            raise ValueError("Negative Binomial returned invalid predictions")
        return prediction


def fit_negative_binomial_models(features: pd.DataFrame, targets: pd.DataFrame, *, feature_columns: list[str], alpha: float, l2_regularization: float, max_iter: int):
    """Fit fold-local imputation/scaling and NB2 models for corner targets."""
    _validate_features(features, feature_columns)
    matrix = features.set_index("match_id").loc[targets.index, feature_columns]
    imputer, scaler = SimpleImputer(strategy="median"), StandardScaler()
    transformed = scaler.fit_transform(imputer.fit_transform(matrix))
    design = np.column_stack([np.ones(len(transformed)), transformed])
    models = {}
    for target in ("home_corners_90", "away_corners_90"):
        values = pd.to_numeric(targets[target], errors="raise")
        valid = values.notna().to_numpy()
        model = NegativeBinomialRegressor(alpha=alpha, l2_regularization=l2_regularization, max_iter=max_iter)
        model.fit(design[valid], values.to_numpy(dtype=float)[valid])
        models[target] = model
    return {"imputer": imputer, "scaler": scaler, "models": models}, feature_columns


def predict_negative_binomial_models(bundle, features: pd.DataFrame, *, feature_columns: list[str]) -> pd.DataFrame:
    _validate_features(features, feature_columns)
    matrix = features.set_index("match_id").loc[:, feature_columns]
    transformed = bundle["scaler"].transform(bundle["imputer"].transform(matrix))
    design = np.column_stack([np.ones(len(transformed)), transformed])
    prediction = pd.DataFrame({target: bundle["models"][target].predict(design) for target in ("home_corners_90", "away_corners_90")}, index=matrix.index)
    return prediction.loc[:, ["home_corners_90", "away_corners_90"]]
