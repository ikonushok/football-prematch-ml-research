"""Availability-gated calendar, season and head-to-head features."""
import numpy as np
import pandas as pd


def build_match_context(matches):
    """Return match-indexed feature blocks using only released, scored matches."""
    required = ["match_id", "kickoff_utc", "availability_time", "home_team_id",
                "away_team_id", "league_id", "season_id", "home_goals_90", "away_goals_90"]
    if not set(required).issubset(matches) or not matches.match_id.is_unique:
        raise ValueError("Invalid match context schema")
    data = matches[required].reset_index(drop=True)
    t = pd.to_datetime(data.kickoff_utc).to_numpy(dtype="datetime64[ns]")
    a = pd.to_datetime(data.availability_time).to_numpy(dtype="datetime64[ns]")
    if np.isnat(t).any() or np.isnat(a).any() or (a <= t).any():
        raise ValueError("Availability must follow kickoff")
    t, a = t.astype("int64") / 8.64e13, a.astype("int64") / 8.64e13
    home, away = data.home_team_id.to_numpy(), data.away_team_id.to_numpy()
    if pd.isna(home).any() or pd.isna(away).any() or (home == away).any():
        raise ValueError("Two distinct teams required")
    goals = data[["home_goals_90", "away_goals_90"]].to_numpy(dtype=float)
    if np.isinf(goals).any() or np.any(np.isfinite(goals) & ((goals < 0) | (goals != np.floor(goals)))):
        raise ValueError("Invalid goals")
    scored = np.isfinite(goals).all(axis=1)
    n = len(data)
    rows = np.tile(np.arange(n), 2)
    side = np.repeat([0, 1], n)
    app = pd.DataFrame({"team": np.concatenate([home, away]), "row": rows, "side": side,
                        "league": np.tile(data.league_id.to_numpy(), 2),
                        "season": np.tile(data.season_id.to_numpy(), 2)})
    calendar = np.full((n, 2, 5), np.nan)
    season = np.full((n, 2, 4), np.nan)
    for _, group in app.groupby("team", sort=False):
        r, s = group.row.to_numpy(), group.side.to_numpy()
        valid = np.flatnonzero(scored[r])
        order = valid[np.argsort(a[r[valid]], kind="stable")]
        hr, hs = r[order], s[order]
        pos = np.searchsorted(a[hr], t[r], side="left")
        if len(hr):
            # Select most recent kickoff among released matches, even with variable delays.
            rank = np.lexsort((data.match_id.to_numpy()[hr], t[hr]))
            inverse = np.empty(len(rank), dtype=int)
            inverse[rank] = np.arange(len(rank))
            last = rank[np.maximum.accumulate(inverse)]
            j = np.maximum(pos - 1, 0)
            last_row, last_side = hr[last[j]], hs[last[j]]
            calendar[r, s, 0] = np.where(pos > 0, np.minimum(t[r] - t[last_row], 365), np.nan)
            calendar[r, s, 1] = np.where(pos > 0, (s != last_side).astype(float), np.nan)
        calendar[r, s, 2] = pos
        for col, days in ((3, 7), (4, 30)):
            calendar[r, s, col] = pos - np.searchsorted(a[hr], t[r] - days, side="left")
    # Three points for a win and one for a draw are a standardized proxy.
    for _, group in app.groupby(["team", "league", "season"], sort=False, dropna=True):
        r, s = group.row.to_numpy(), group.side.to_numpy()
        valid = np.flatnonzero(scored[r])
        order = valid[np.argsort(a[r[valid]], kind="stable")]
        hr, hs = r[order], s[order]
        pos = np.searchsorted(a[hr], t[r], side="left")
        gf, ga = goals[hr, hs], goals[hr, 1-hs]
        points = np.where(gf > ga, 3., np.where(gf == ga, 1., 0.))
        vals = np.column_stack([points, gf, ga])
        sums = np.vstack([np.zeros(3), np.cumsum(vals, axis=0)])[pos]
        season[r, s, 0] = pos
        season[r, s, 1:] = (sums + np.array([1.3, 1.3, 1.3]) * 5) / (pos[:, None] + 5)
    h2h = np.zeros((n, 3))
    pairs = pd.DataFrame({"lo": np.minimum(home, away), "hi": np.maximum(home, away)})
    for _, group in pairs.groupby(["lo", "hi"], sort=False):
        r = group.index.to_numpy()
        hist = r[scored[r]]
        hist = hist[np.argsort(a[hist], kind="stable")]
        pos = np.searchsorted(a[hist], t[r], side="left")
        sign = np.where(home[hist] < away[hist], 1., -1.)
        diff = (goals[hist, 0] - goals[hist, 1]) * sign
        sums = np.r_[0., np.cumsum(diff)]
        h2h[r, 0] = pos
        h2h[r, 1] = sums[pos] * np.where(home[r] < away[r], 1., -1.) / (pos + 5)
        h2h[r, 2] = np.r_[0., np.cumsum(np.abs(diff))][pos] / (pos + 5)
    index = pd.Index(data.match_id, name="match_id")
    def frame(values, names):
        cols = [f"ctx_{s}_{v}" for s in ("home", "away") for v in names]
        return pd.DataFrame(values.reshape(n, -1), index=index, columns=cols)
    return {
        "calendar": frame(calendar, ["rest_days", "venue_change", "matches", "releases_7d", "releases_30d"]),
        "season": frame(season, ["season_matches", "season_points_pg", "season_gf_pg", "season_ga_pg"]),
        "h2h": pd.DataFrame(h2h, index=index, columns=["ctx_h2h_n", "ctx_h2h_goal_diff", "ctx_h2h_abs_diff"]),
    }
