"""Fold-local Poisson histogram gradient boosting for four count targets."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.feature_state import TARGETS
from src.poisson_glm import _validate_features, default_feature_columns


def default_gbdt_feature_columns() -> list[str]:
    """Return the compact safe state schema, including venue history."""
    return default_feature_columns(include_venue=True)


def fit_poisson_gbdt_models(
    features: pd.DataFrame,
    targets: pd.DataFrame,
    *,
    target_names: tuple[str, ...] = TARGETS,
    feature_columns: list[str] | None = None,
    sample_weights: dict[str, pd.Series] | None = None,
    learning_rate: float,
    max_iter: int,
    max_leaf_nodes: int,
    min_samples_leaf: int,
    l2_regularization: float,
    random_state: int | None = None,
) -> tuple[dict[str, Pipeline], list[str]]:
    """Fit independent train-fold-only imputer/Poisson GBDT pipelines."""
    parameters = (learning_rate, max_iter, max_leaf_nodes, min_samples_leaf, l2_regularization)
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if not all(isinstance(value, int) and value > 0 for value in (max_iter, max_leaf_nodes, min_samples_leaf)):
        raise ValueError("max_iter, max_leaf_nodes and min_samples_leaf must be positive integers")
    if not np.isfinite(l2_regularization) or l2_regularization < 0:
        raise ValueError("l2_regularization must be finite and non-negative")

    columns = feature_columns or default_gbdt_feature_columns()
    _validate_features(features, columns)
    if not targets.index.is_unique or set(targets.index) != set(features["match_id"]):
        raise ValueError("Feature and target match_id sets must agree exactly")
    if not target_names or not set(target_names).issubset(TARGETS):
        raise ValueError("Invalid targets")
    missing_targets = [target for target in target_names if target not in targets.columns]
    if missing_targets:
        raise ValueError(f"Missing target columns: {', '.join(missing_targets)}")

    matrix = features.set_index("match_id").loc[targets.index, columns]
    models: dict[str, Pipeline] = {}
    for target in target_names:
        y = pd.to_numeric(targets[target], errors="raise")
        valid = y.notna()
        if not valid.any():
            raise ValueError(f"No observed training labels for {target}")
        values = y.loc[valid].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any() or (values != np.floor(values)).any():
            raise ValueError(f"Invalid training labels for {target}")
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", HistGradientBoostingRegressor(
                loss="poisson", learning_rate=learning_rate, max_iter=max_iter,
                max_leaf_nodes=max_leaf_nodes, min_samples_leaf=min_samples_leaf,
                l2_regularization=l2_regularization, early_stopping=False, random_state=random_state,
            )),
        ])
        if sample_weights is None:
            pipeline.fit(matrix.loc[valid], values)
        else:
            if target not in sample_weights or not sample_weights[target].index.is_unique:
                raise ValueError(f"Missing or duplicate weights for {target}")
            w = sample_weights[target].reindex(y.index[valid]).to_numpy(dtype=float)
            if not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
                raise ValueError(f"Invalid weights for {target}")
            pipeline.fit(matrix.loc[valid], values, model__sample_weight=w)
        models[target] = pipeline
    return models, columns


def predict_poisson_gbdt_models(
    models: dict[str, Pipeline], features: pd.DataFrame, *, feature_columns: list[str]
) -> pd.DataFrame:
    """Predict with frozen GBDT pipelines and enforce count-expectation validity."""
    _validate_features(features, feature_columns)
    if set(models) != set(TARGETS):
        raise ValueError("Expected one fitted model for each target")
    matrix = features.set_index("match_id").loc[:, feature_columns]
    prediction = pd.DataFrame({target: models[target].predict(matrix) for target in TARGETS}, index=matrix.index)
    values = prediction.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Poisson GBDT returned invalid predictions")
    return prediction.loc[:, TARGETS]
