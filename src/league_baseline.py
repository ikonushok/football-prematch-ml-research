"""Frozen-parameter E001 predictor based on point-in-time league priors."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.feature_state import TARGETS


def predict_league_priors(features: pd.DataFrame) -> pd.DataFrame:
    """Map the four point-in-time prior columns to count predictions.

    E001 has no learned estimator or preprocessing. Its only changing object is
    the deterministic FeatureState supplied by the chronological processor.
    """
    required = ["match_id", *[f"{target}_prior" for target in TARGETS]]
    missing = [column for column in required if column not in features.columns]
    if missing:
        raise ValueError(f"Missing E001 feature columns: {', '.join(missing)}")
    if features["match_id"].isna().any() or not features["match_id"].is_unique:
        raise ValueError("match_id must be non-null and unique")
    prediction = features.set_index("match_id")[[f"{target}_prior" for target in TARGETS]].copy()
    prediction.columns = TARGETS
    values = prediction.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("E001 requires finite non-negative point-in-time priors")
    return prediction


def predict_shrunk_team_rates(features: pd.DataFrame, *, shrinkage: float) -> pd.DataFrame:
    """E002: blend team attack/defence histories with point-in-time priors.

    For each side-specific target, both the scoring team's ``for`` history and
    the opponent's ``against`` history are shrunk to the league prior before
    their arithmetic mean is used as the count expectation.
    """
    if not np.isfinite(shrinkage) or shrinkage <= 0:
        raise ValueError("shrinkage must be a finite positive number")
    required = ["match_id"]
    specs = (
        ("home_goals_90", "home", "away", "goals"),
        ("away_goals_90", "away", "home", "goals"),
        ("home_corners_90", "home", "away", "corners"),
        ("away_corners_90", "away", "home", "corners"),
    )
    for target, attack, defence, kind in specs:
        required.extend((
            f"{target}_prior",
            f"{attack}_{kind}_for_sum", f"{attack}_{kind}_for_n",
            f"{defence}_{kind}_against_sum", f"{defence}_{kind}_against_n",
        ))
    missing = [column for column in required if column not in features.columns]
    if missing:
        raise ValueError(f"Missing E002 feature columns: {', '.join(missing)}")
    if features["match_id"].isna().any() or not features["match_id"].is_unique:
        raise ValueError("match_id must be non-null and unique")

    prediction = pd.DataFrame(index=features["match_id"])
    for target, attack, defence, kind in specs:
        prior = features[f"{target}_prior"].to_numpy(dtype=float)
        attack_sum = features[f"{attack}_{kind}_for_sum"].to_numpy(dtype=float)
        attack_n = features[f"{attack}_{kind}_for_n"].to_numpy(dtype=float)
        defence_sum = features[f"{defence}_{kind}_against_sum"].to_numpy(dtype=float)
        defence_n = features[f"{defence}_{kind}_against_n"].to_numpy(dtype=float)
        if not np.isfinite(prior).all() or (prior < 0).any():
            raise ValueError(f"Invalid point-in-time prior for {target}")
        attack_rate = (attack_sum + shrinkage * prior) / (attack_n + shrinkage)
        defence_rate = (defence_sum + shrinkage * prior) / (defence_n + shrinkage)
        prediction[target] = (attack_rate + defence_rate) / 2.0
    return prediction.loc[:, TARGETS]
