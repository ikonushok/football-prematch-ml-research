"""Point-in-time histories of provider match statistics."""
import numpy as np
import pandas as pd


def build_team_statistics(matches, fields, *, half_life_days=90., team_shrinkage=10., league_shrinkage=50.):
    """Return separate value and coverage frames, indexed by match_id.

    Only statistics with availability strictly before kickoff enter histories.
    League priors are expanding, smoothed toward the as-of global mean.
    """
    required = ["match_id", "kickoff_utc", "availability_time", "home_team_id", "away_team_id",
                "league_id", *[f"{f}_{s}" for f in fields for s in ("h", "a")]]
    if not set(required).issubset(matches) or not matches.match_id.is_unique:
        raise ValueError("Invalid statistics schema")
    if min(half_life_days, team_shrinkage, league_shrinkage) <= 0:
        raise ValueError("Positive decay and shrinkage required")
    kickoff = pd.to_datetime(matches.kickoff_utc).to_numpy(dtype="datetime64[ns]")
    available = pd.to_datetime(matches.availability_time).to_numpy(dtype="datetime64[ns]")
    if np.isnat(kickoff).any() or np.isnat(available).any() or (available <= kickoff).any():
        raise ValueError("Availability must follow kickoff")
    t = kickoff.astype("int64") / 1e9 / 86400
    a = available.astype("int64") / 1e9 / 86400
    n, k = len(matches), len(fields)
    values = np.stack([matches[[f"{f}_h" for f in fields]].to_numpy(dtype=float),
                       matches[[f"{f}_a" for f in fields]].to_numpy(dtype=float)], axis=1)
    if np.isinf(values).any() or np.any(np.isfinite(values) & (values < 0)):
        raise ValueError("Negative or infinite statistics")
    valid = np.isfinite(values)
    sums = np.where(valid, values, 0)
    # Expanding global and league priors across both sides.
    totals, counts = sums.sum(axis=1), valid.sum(axis=1)
    def asof(indices):
        order = indices[np.argsort(a[indices], kind="stable")]
        pos = np.searchsorted(a[order], t[indices], side="left")
        cs = np.vstack([np.zeros(k), np.cumsum(totals[order], axis=0)])
        cn = np.vstack([np.zeros(k), np.cumsum(counts[order], axis=0)])
        return cs[pos], cn[pos]
    global_sum, global_n = asof(np.arange(n))
    global_mean = np.divide(global_sum, global_n, out=np.full_like(global_sum, np.nan), where=global_n > 0)
    prior = global_mean.copy()
    league_groups = pd.Series(np.arange(n)).groupby(matches.league_id.to_numpy(), sort=False, dropna=True)
    for indices in league_groups:
        ix = indices[1].to_numpy()
        ls, ln = asof(ix)
        fallback = np.where(np.isfinite(global_mean[ix]), global_mean[ix], 0.)
        prior[ix] = np.where(global_n[ix] > 0, (ls + league_shrinkage * fallback) / (ln + league_shrinkage), np.nan)
    teams = np.concatenate([matches.home_team_id, matches.away_team_id])
    if pd.isna(teams).any() or (matches.home_team_id == matches.away_team_id).any():
        raise ValueError("Invalid team IDs")
    appearances = pd.DataFrame({"team": teams, "row": np.tile(np.arange(n), 2), "side": np.repeat([0,1], n)})
    out = np.empty((n, 2, 2, k))
    coverage = np.empty_like(out)
    rate = np.log(2.) / half_life_days
    for _, group in appearances.groupby("team", sort=False):
        rows, sides = group.row.to_numpy(), group.side.to_numpy()
        order = np.argsort(a[rows], kind="stable")
        hist, hs = rows[order], sides[order]
        pos = np.searchsorted(a[hist], t[rows], side="left")
        # Direction 0 is team for, direction 1 is opponent for.
        oriented = np.stack([values[hist, hs], values[hist, 1-hs]], axis=1)
        ok = np.isfinite(oriented)
        origin = t[hist].min()
        w = np.exp(rate * (t[hist] - origin))[:, None, None]
        cs = np.concatenate([np.zeros((1,2,k)), np.cumsum(np.where(ok, oriented, 0) * w, axis=0)])
        cn = np.concatenate([np.zeros((1,2,k)), np.cumsum(ok * w, axis=0)])
        decay = np.exp(-rate * (t[rows]-origin))[:, None, None]
        weighted_sum, weighted_n = cs[pos] * decay, cn[pos] * decay
        out[rows, sides] = (weighted_sum + team_shrinkage * prior[rows,None,:]) / (weighted_n + team_shrinkage)
        coverage[rows, sides] = np.log1p(weighted_n)
    index = pd.Index(matches.match_id, name="match_id")
    cols = [f"stat_{f}_{s}_{d}" for s in ("home", "away") for d in ("for", "against") for f in fields]
    count_cols = [f"{c}_history" for c in cols]
    return (pd.DataFrame(out.reshape(n,-1), index=index, columns=cols),
            pd.DataFrame(coverage.reshape(n,-1), index=index, columns=count_cols))
