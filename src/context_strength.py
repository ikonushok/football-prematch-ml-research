"""As-of season rank proxies and recent opponent strength."""
import numpy as np
import pandas as pd


def build_context_strength(matches, season_features):
    """Use standardized points rates, not official competition standings."""
    d = matches.reset_index(drop=True)
    t = pd.to_datetime(d.kickoff_utc).to_numpy(dtype="datetime64[ns]").astype("int64") / 8.64e13
    a = pd.to_datetime(d.availability_time).to_numpy(dtype="datetime64[ns]").astype("int64") / 8.64e13
    if (a <= t).any() or not d.match_id.is_unique:
        raise ValueError("Invalid availability or IDs")
    h, v = d.home_team_id.to_numpy(), d.away_team_id.to_numpy()
    g = d[["home_goals_90", "away_goals_90"]].to_numpy(dtype=float)
    valid = np.isfinite(g).all(axis=1)
    n = len(d)
    rank = np.full((n, 3), np.nan)
    for _, group in d.groupby(["league_id", "season_id"], sort=False, dropna=True):
        rows = group.index.to_numpy()
        queries = rows[np.argsort(t[rows], kind="stable")]
        hist = rows[valid[rows]]
        hist = hist[np.argsort(a[hist], kind="stable")]
        state, cursor = {}, 0
        for r in queries:
            while cursor < len(hist) and a[hist[cursor]] < t[r]:
                j = hist[cursor]
                cursor += 1
                hg, ag = g[j]
                for team, points in ((h[j], 3 if hg > ag else 1 if hg == ag else 0),
                                     (v[j], 3 if ag > hg else 1 if ag == hg else 0)):
                    total, games = state.get(team, (0., 0))
                    state[team] = (total + points, games + 1)
            if not state:
                continue
            rates = np.array([(p + 6.5) / (m + 5) for p, m in state.values()])
            for side, team in enumerate((h[r], v[r])):
                if team in state:
                    p, m = state[team]
                    rate = (p + 6.5) / (m + 5)
                    rank[r, side] = ((rates < rate).sum() + .5 * (rates == rate).sum()) / len(rates)
            rank[r, 2] = rank[r, 0] - rank[r, 1]
    ids = pd.Index(d.match_id, name="match_id")
    season = season_features.loc[ids, ["ctx_home_season_points_pg", "ctx_away_season_points_pg"]].to_numpy()
    # Opponent strength is its points rate immediately before the historical match.
    app = pd.DataFrame({"team": np.concatenate([h, v]), "row": np.tile(np.arange(n), 2),
                        "side": np.repeat([0, 1], n)})
    strength = np.full((n, 2), 1.3)
    for _, group in app.groupby("team", sort=False):
        rows, sides = group.row.to_numpy(), group.side.to_numpy()
        ix = np.flatnonzero(valid[rows])
        ix = ix[np.argsort(a[rows[ix]], kind="stable")]
        hr, hs = rows[ix], sides[ix]
        pos = np.searchsorted(a[hr], t[rows], side="left")
        if not len(hr):
            continue
        origin = t[hr].min()
        w = np.exp(np.log(2) * (t[hr] - origin) / 90)
        opp = np.nan_to_num(season[hr, 1-hs], nan=1.3)
        sums = np.r_[0., np.cumsum(opp*w)]
        counts = np.r_[0., np.cumsum(w)]
        decay = np.exp(-np.log(2) * (t[rows]-origin) / 90)
        strength[rows, sides] = (sums[pos]*decay + 13.) / (counts[pos]*decay + 10.)
    return {
        "rank": pd.DataFrame(rank, index=ids, columns=["ctx_home_rank_proxy", "ctx_away_rank_proxy", "ctx_rank_gap"]),
        "opposition": pd.DataFrame(strength, index=ids, columns=["ctx_home_opposition", "ctx_away_opposition"]),
    }
