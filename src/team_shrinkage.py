"""Smoothed expanding team rates from point-in-time base-state sums."""
import pandas as pd
import numpy as np


def expanding_team_rates(base, *, shrinkage=10.0):
    if not np.isfinite(shrinkage) or shrinkage <= 0 or not base.index.is_unique:
        raise ValueError("Positive shrinkage and unique match index required")
    result = {}
    for side in ("home", "away"):
        for kind in ("goals", "corners"):
            for direction in ("for", "against"):
                scoring_side = side if direction == "for" else ("away" if side == "home" else "home")
                prior = base[f"{scoring_side}_{kind}_90_prior"]
                prefix = f"{side}_{kind}_{direction}"
                result[f"{side}_expanding_{kind}_{direction}"] = (
                    base[f"{prefix}_sum"] + shrinkage * prior
                ) / (base[f"{prefix}_n"] + shrinkage)
    return pd.DataFrame(result, index=base.index)
