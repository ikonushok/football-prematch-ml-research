"""Fold-local Poisson GLM for four point-in-time football count targets."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.feature_state import TARGETS


def default_feature_columns(*, include_venue: bool = False) -> list[str]:
    columns = ["home_history_matches", "away_history_matches", "league_history_matches", "global_history_matches"]
    for prefix in ("home", "away"):
        for kind in ("goals", "corners"):
            for direction in ("for", "against"):
                columns.extend((f"{prefix}_{kind}_{direction}_n", f"{prefix}_{kind}_{direction}_mean"))
                if include_venue:
                    columns.extend((f"{prefix}_venue_{kind}_{direction}_n", f"{prefix}_venue_{kind}_{direction}_mean"))
    for target in TARGETS:
        columns.extend((f"league_{target}_n", f"league_{target}_mean", f"global_{target}_mean", f"{target}_prior"))
    return columns


def _validate_features(features: pd.DataFrame, columns: list[str]) -> None:
    missing = [column for column in ["match_id", *columns] if column not in features.columns]
    if missing:
        raise ValueError(f"Missing GLM feature columns: {', '.join(missing)}")
    if features["match_id"].isna().any() or not features["match_id"].is_unique:
        raise ValueError("match_id must be non-null and unique")


def fit_poisson_models(features: pd.DataFrame, targets: pd.DataFrame, *, alpha: float, feature_columns: list[str] | None = None, sample_weight: pd.Series | None = None) -> tuple[dict[str, Pipeline], list[str]]:
    """Fit four independent pipelines; all preprocessing is fold-local."""
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be finite and non-negative")
    columns = feature_columns or default_feature_columns()
    _validate_features(features, columns)
    if not targets.index.is_unique or set(targets.index) != set(features["match_id"]):
        raise ValueError("Feature and target match_id sets must agree exactly")
    missing_targets = [target for target in TARGETS if target not in targets.columns]
    if missing_targets:
        raise ValueError(f"Missing target columns: {', '.join(missing_targets)}")

    indexed = features.set_index("match_id").loc[targets.index, columns]
    if sample_weight is not None:
        sample_weight = pd.Series(sample_weight, index=sample_weight.index).reindex(targets.index)
        weights = sample_weight.to_numpy(dtype=float)
        if not np.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError("sample_weight must be finite and strictly positive")
    models: dict[str, Pipeline] = {}
    for target in TARGETS:
        y = pd.to_numeric(targets[target], errors="raise")
        valid = y.notna()
        if not valid.any():
            raise ValueError(f"No observed training labels for {target}")
        values = y.loc[valid].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any() or (values != np.floor(values)).any():
            raise ValueError(f"Invalid training labels for {target}")
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", PoissonRegressor(alpha=alpha, max_iter=300)),
        ])
        fit_params = {} if sample_weight is None else {"model__sample_weight": sample_weight.loc[valid].to_numpy(dtype=float)}
        pipeline.fit(indexed.loc[valid], values, **fit_params)
        models[target] = pipeline
    return models, columns


def predict_poisson_models(models: dict[str, Pipeline], features: pd.DataFrame, *, feature_columns: list[str]) -> pd.DataFrame:
    """Predict all four count expectations with frozen fitted pipelines."""
    _validate_features(features, feature_columns)
    if set(models) != set(TARGETS):
        raise ValueError("Expected one fitted model for each target")
    matrix = features.set_index("match_id").loc[:, feature_columns]
    prediction = pd.DataFrame({target: models[target].predict(matrix) for target in TARGETS}, index=matrix.index)
    values = prediction.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Poisson GLM returned invalid predictions")
    return prediction.loc[:, TARGETS]


def exponential_time_weights(kickoff: pd.Series, *, cutoff: object, half_life_days: float) -> pd.Series:
    """Return strictly positive fold-local weights for past training matches."""
    if not np.isfinite(half_life_days) or half_life_days <= 0:
        raise ValueError("half_life_days must be finite and positive")
    times = pd.to_datetime(kickoff, errors="raise")
    cutoff_time = pd.Timestamp(cutoff)
    age_days = (cutoff_time - times).dt.total_seconds() / 86400.0
    if age_days.isna().any() or (age_days <= 0).any():
        raise ValueError("Training kickoffs must be strictly earlier than the fold cutoff")
    return pd.Series(np.exp(-np.log(2.0) * age_days / half_life_days), index=kickoff.index)
