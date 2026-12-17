"""Score-driven, availability-gated attack and defence histories."""
import numpy as np
import pandas as pd

from src.feature_state import TARGETS


def build_score_states(matches, priors, *, step, half_life_days=None, state_limit=1.5, innovation_limit=3.):
    """Produce prematch state features and direct count means without fitting on future rows."""
    if not np.isfinite(step) or step < 0 or state_limit <= 0 or innovation_limit <= 0:
        raise ValueError("Invalid update parameters")
    if half_life_days is not None and (not np.isfinite(half_life_days) or half_life_days <= 0):
        raise ValueError("Invalid half-life")
    required = ["match_id", "kickoff_utc", "availability_time", "home_team_id", "away_team_id", *TARGETS]
    if not set(required).issubset(matches) or not matches.match_id.is_unique:
        raise ValueError("Invalid match schema")
    ids = pd.Index(matches.match_id, name="match_id")
    if not priors.index.is_unique or set(ids) != set(priors.index):
        raise ValueError("Prior IDs must match")
    kickoff = pd.to_datetime(matches.kickoff_utc).to_numpy(dtype="datetime64[ns]")
    available = pd.to_datetime(matches.availability_time).to_numpy(dtype="datetime64[ns]")
    if np.isnat(kickoff).any() or np.isnat(available).any() or (available <= kickoff).any():
        raise ValueError("Availability must follow kickoff")
    teams = matches[["home_team_id", "away_team_id"]].to_numpy()
    if pd.isna(teams).any() or (teams[:, 0] == teams[:, 1]).any():
        raise ValueError("Invalid teams")
    y = matches.loc[:, list(TARGETS)].to_numpy(dtype=float)
    if np.isinf(y).any() or np.any(np.isfinite(y) & ((y < 0) | (y != np.floor(y)))):
        raise ValueError("Invalid targets")
    prior = priors.loc[ids, [f"{t}_prior" for t in TARGETS]].to_numpy(dtype=float)
    # Fixed cold-start constants are used only before any league/global observation.
    prior = np.where(np.isfinite(prior) & (prior > 0), prior, np.array([1.4, 1.1, 5., 4.]))
    order = np.argsort(kickoff, kind="stable")
    releases = np.argsort(available, kind="stable")
    times = kickoff.astype("int64") / 1e9 / 86400
    release_times = available.astype("int64") / 1e9 / 86400
    states = {}
    last = {}
    means = np.empty_like(y)
    features = np.empty((len(matches), 8))

    def state(team, time):
        if team not in states:
            states[team] = np.zeros((2, 2))  # family x attack/defence
            last[team] = time
        if half_life_days is not None:
            states[team] *= np.exp2(-(time-last[team]) / half_life_days)
        last[team] = time
        return states[team]

    cursor = 0
    for row in order:
        t = times[row]
        while cursor < len(matches) and available[releases[cursor]] < kickoff[row]:
            past = releases[cursor]
            cursor += 1
            home, away = teams[past]
            hs, aws = state(home, release_times[past]), state(away, release_times[past])
            for family in range(2):
                for side in range(2):
                    j = 2*family + side
                    if not np.isfinite(y[past, j]):
                        continue
                    innovation = np.clip((y[past,j]-means[past,j]) / np.sqrt(means[past,j]),
                                         -innovation_limit, innovation_limit)
                    attack, defence = (hs, aws) if side == 0 else (aws, hs)
                    attack[family, 0] += step * innovation
                    defence[family, 1] -= step * innovation
            np.clip(hs, -state_limit, state_limit, out=hs)
            np.clip(aws, -state_limit, state_limit, out=aws)
        home, away = teams[row]
        hs, aws = state(home, t), state(away, t)
        features[row] = np.concatenate([hs.ravel(), aws.ravel()])
        for family in range(2):
            means[row, 2*family] = prior[row, 2*family] * np.exp(hs[family,0] - aws[family,1])
            means[row, 2*family+1] = prior[row, 2*family+1] * np.exp(aws[family,0] - hs[family,1])
    columns = [f"score_{side}_{family}_{effect}" for side in ("home", "away")
               for family in ("goals", "corners") for effect in ("attack", "defence")]
    return pd.DataFrame(features, index=ids, columns=columns), pd.DataFrame(means, index=ids, columns=TARGETS)
