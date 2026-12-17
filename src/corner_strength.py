"""Availability-gated, opponent-adjusted historical corner residuals."""
import numpy as np
import pandas as pd


def corner_residual_features(matches, base, *, half_life=90., shrinkage=10.):
    """Summarize past log residuals by team for and against its opponents."""
    if half_life <= 0 or shrinkage <= 0:
        raise ValueError("Positive half-life and shrinkage required")
    ids = pd.Index(matches.match_id, name="match_id")
    if not ids.is_unique or not base.index.is_unique or set(ids) != set(base.index):
        raise ValueError("Unique matching IDs required")
    b = base.loc[ids]
    t = pd.to_datetime(matches.kickoff_utc).to_numpy(dtype="datetime64[ns]").astype("int64") / 8.64e13
    a = pd.to_datetime(matches.availability_time).to_numpy(dtype="datetime64[ns]").astype("int64") / 8.64e13
    if matches[["kickoff_utc", "availability_time"]].isna().any().any() or (a <= t).any():
        raise ValueError("Availability must follow kickoff")
    teams = matches[["home_team_id", "away_team_id"]].to_numpy()
    if pd.isna(teams).any() or (teams[:, 0] == teams[:, 1]).any():
        raise ValueError("Distinct teams required")
    y = matches[["home_corners_90", "away_corners_90"]].to_numpy(dtype=float)
    if np.isinf(y).any() or np.any(np.isfinite(y) & ((y < 0) | (y != np.floor(y)))):
        raise ValueError("Invalid corners")
    rates = np.column_stack([
        b.home_ewma_corners_for_90d * b.away_ewma_corners_against_90d / b.home_corners_90_prior,
        b.away_ewma_corners_for_90d * b.home_ewma_corners_against_90d / b.away_corners_90_prior,
    ])
    rates = np.where(np.isfinite(rates) & (rates > 0), rates, np.nan)
    residual = np.log((y + 1) / (rates + 1))
    # Each appearance contributes its own scoring and conceding residual.
    app = pd.DataFrame({"team": teams.ravel(), "row": np.repeat(np.arange(len(matches)), 2),
                        "side": np.tile([0, 1], len(matches))})
    out = np.zeros((len(matches), 2, 2), dtype=np.float32)
    decay_rate = np.log(2) / half_life
    for _, group in app.groupby("team", sort=False):
        rows, side = group.row.to_numpy(), group.side.to_numpy()
        order = np.argsort(a[rows], kind="stable")
        hist, hs = rows[order], side[order]
        pos = np.searchsorted(a[hist], t[rows], side="left")
        vals = np.column_stack([residual[hist, hs], residual[hist, 1-hs]])
        valid = np.isfinite(vals)
        origin = t[hist].min()
        w = np.exp(decay_rate * (t[hist] - origin))[:, None]
        sums = np.vstack([np.zeros(2), np.cumsum(np.where(valid, vals, 0) * w, axis=0)])
        counts = np.vstack([np.zeros(2), np.cumsum(valid * w, axis=0)])
        decay = np.exp(-decay_rate * (t[rows] - origin))[:, None]
        out[rows, side] = sums[pos] * decay / (counts[pos] * decay + shrinkage)
    return pd.DataFrame(out.reshape(len(matches), 4), index=ids,
                        columns=[f"{s}_corner_adjusted_{d}" for s in ("home", "away") for d in ("for", "against")])
