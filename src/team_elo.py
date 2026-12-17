"""Availability-gated Elo histories with stored pre-match expectations."""
import numpy as np
import pandas as pd


def build_team_elo(matches, *, initial=1500., k=20., home_advantage=60., scale=400., margin_cap=2.):
    required = ["match_id", "kickoff_utc", "availability_time", "home_team_id", "away_team_id",
                "home_goals_90", "away_goals_90"]
    if not set(required).issubset(matches) or not matches.match_id.is_unique:
        raise ValueError("Invalid match schema")
    if k <= 0 or scale <= 0 or margin_cap < 1:
        raise ValueError("Invalid Elo parameters")
    data = matches.loc[:, required].reset_index(drop=True)
    kickoff = pd.to_datetime(data.kickoff_utc).to_numpy(dtype="datetime64[ns]")
    available = pd.to_datetime(data.availability_time).to_numpy(dtype="datetime64[ns]")
    if np.isnat(kickoff).any() or np.isnat(available).any() or (available <= kickoff).any():
        raise ValueError("Availability must strictly follow kickoff")
    teams = data[["home_team_id", "away_team_id"]].to_numpy()
    if pd.isna(teams).any() or (teams[:, 0] == teams[:, 1]).any():
        raise ValueError("Two distinct teams required")
    goals = data[["home_goals_90", "away_goals_90"]].to_numpy(dtype=float)
    if np.isinf(goals).any() or np.any(np.isfinite(goals) & ((goals < 0) | (goals != np.floor(goals)))):
        raise ValueError("Invalid goals")
    order = np.argsort(kickoff, kind="stable")
    releases = np.argsort(available, kind="stable")
    states = [{}, {}]
    expected = np.full((len(data), 2), np.nan)
    output = np.empty((len(data), 2, 4))
    cursor = 0
    for row in order:
        while cursor < len(data) and available[releases[cursor]] < kickoff[row]:
            past = releases[cursor]
            cursor += 1
            if not np.isfinite(goals[past]).all():
                continue
            home, away = teams[past]
            hg, ag = goals[past]
            outcome = 1. if hg > ag else (0. if hg < ag else .5)
            for variant in (0, 1):
                if not np.isfinite(expected[past, variant]):
                    raise ValueError("Missing pre-match expectation")
                weight = 1. if variant == 0 else min(np.sqrt(max(1., abs(hg-ag))), margin_cap)
                delta = k * weight * (outcome - expected[past, variant])
                state = states[variant]
                state[home] = state.get(home, initial) + delta
                state[away] = state.get(away, initial) - delta
        home, away = teams[row]
        for variant in (0, 1):
            state = states[variant]
            h, a = state.get(home, initial), state.get(away, initial)
            diff = h + home_advantage - a
            prob = 1. / (1. + 10. ** np.clip(-diff / scale, -20, 20))
            expected[row, variant] = prob
            output[row, variant] = (h, a, diff, prob)
    index = pd.Index(data.match_id, name="match_id")
    return {name: pd.DataFrame(output[:, i, :], index=index,
                                columns=[f"{name}_{c}" for c in ("home", "away", "difference", "expected")])
            for i, name in enumerate(("elo_result", "elo_margin"))}
