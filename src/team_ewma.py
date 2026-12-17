"""Availability-gated, exponentially weighted team count histories."""
import numpy as np
import pandas as pd

from src.feature_state import TARGETS


def build_team_ewma(matches, priors, *, half_lives=(30, 90, 365), shrinkage=10.0):
    """Return one match-indexed feature frame per half-life.

    Weight decays from kickoff. A result enters only when availability < query
    kickoff. Priors are the point-in-time league/global priors of the base state.
    """
    required = ["match_id", "kickoff_utc", "availability_time", "home_team_id", "away_team_id", *TARGETS]
    if not set(required).issubset(matches) or not matches.match_id.is_unique:
        raise ValueError("Invalid match schema or duplicate IDs")
    if not priors.index.is_unique or set(priors.index) != set(matches.match_id):
        raise ValueError("Prior IDs must match history")
    if not np.isfinite(shrinkage) or shrinkage <= 0 or any(not np.isfinite(h) or h <= 0 for h in half_lives):
        raise ValueError("Positive finite half-lives and shrinkage required")
    kickoff = pd.to_datetime(matches.kickoff_utc).to_numpy(dtype="datetime64[ns]").astype("int64") / 1e9 / 86400
    available = pd.to_datetime(matches.availability_time).to_numpy(dtype="datetime64[ns]").astype("int64") / 1e9 / 86400
    if pd.isna(matches.kickoff_utc).any() or pd.isna(matches.availability_time).any() or (available <= kickoff).any():
        raise ValueError("Availability must follow kickoff")
    ids = pd.Index(matches.match_id, name="match_id")
    prior = priors.loc[ids, [f"{t}_prior" for t in TARGETS]].to_numpy(dtype=float)
    y = matches.loc[:, list(TARGETS)].to_numpy(dtype=float)
    if np.any(np.isfinite(y) & ((y < 0) | (y != np.floor(y)))):
        raise ValueError("Invalid observed counts")
    n = len(matches)
    # Each appearance has team-oriented for/against values.
    appearances = pd.DataFrame({"team": np.concatenate([matches.home_team_id, matches.away_team_id]),
                                "row": np.tile(np.arange(n), 2), "side": np.repeat([0, 1], n)})
    if appearances.team.isna().any():
        raise ValueError("Missing team")
    outputs = {h: np.full((n, 2, 4), np.nan) for h in half_lives}
    for _, group in appearances.groupby("team", sort=False):
        rows = group.row.to_numpy()
        sides = group.side.to_numpy()
        order = np.argsort(available[rows], kind="stable")
        hist_rows, hist_sides = rows[order], sides[order]
        pos = np.searchsorted(available[hist_rows], kickoff[rows], side="left")
        vals = y[hist_rows].copy()
        away = hist_sides == 1
        vals[away] = vals[away][:, [1, 0, 3, 2]]
        valid = np.isfinite(vals)
        for half in half_lives:
            rate = np.log(2.0) / half
            # Shift the origin per team to keep exponentials well conditioned.
            local_origin = kickoff[hist_rows].min()
            weights = np.exp(rate * (kickoff[hist_rows] - local_origin))
            sums = np.vstack([np.zeros(4), np.cumsum(np.where(valid, vals, 0) * weights[:, None], axis=0)])
            counts = np.vstack([np.zeros(4), np.cumsum(valid * weights[:, None], axis=0)])
            decay = np.exp(-rate * (kickoff[rows] - local_origin))[:, None]
            weighted_sum, weighted_count = sums[pos] * decay, counts[pos] * decay
            # Prior order for home and away teams in team-oriented coordinates.
            prior_values = prior[rows].copy()
            prior_values[sides == 1] = prior_values[sides == 1][:, [1, 0, 3, 2]]
            values = (weighted_sum + shrinkage * prior_values) / (weighted_count + shrinkage)
            outputs[half][rows, sides] = values
    columns = [f"{side}_ewma_{kind}_{direction}" for side in ("home", "away")
               for kind in ("goals", "corners") for direction in ("for", "against")]
    return {h: pd.DataFrame(values.reshape(n, 8), index=ids, columns=columns).add_suffix(f"_{h}d")
            for h, values in outputs.items()}
