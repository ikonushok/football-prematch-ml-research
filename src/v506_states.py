"""Corner states with configurable shot-credit weight for V506.

Mechanics identical to src.v3_strength.states, but the corners update row uses
shots with weight w instead of the fixed 0.05/0.15 mixes. Release-gated only.
"""
import numpy as np
import pandas as pd


def states_weighted_loop(d, obs, weight):
    """Vectorized-cursor version of the release-gated state updates."""
    if not np.isfinite(weight) or weight < 0:
        raise ValueError("Non-negative finite weight required")
    base = np.array([[1.5, 5, 1.5, 13, 4.5, 2], [1.2, 4.4, 1.2, 11, 3.8, 1.6]])
    mix = np.array([[0, 1, 0, weight, 0, 0]])
    teams, ix = np.unique(d[['home_team_id', 'away_team_id']].values.ravel(), return_inverse=True)
    ix = ix.reshape(-1, 2)
    state = np.zeros((len(teams), 2, len(mix)))
    n = np.zeros(len(teams))
    a = d.availability_time.to_numpy('datetime64[ns]')
    t = d.kickoff_utc.to_numpy('datetime64[ns]')
    if (a <= t).any():
        raise ValueError('release')
    order = np.argsort(a, kind='stable')
    result = np.empty((len(d), 2, 2, len(mix)), np.float32)
    cursor = 0
    released = a[order]
    for row in np.argsort(t, kind='stable'):
        while cursor < len(d) and released[cursor] < t[row]:
            j = order[cursor]
            cursor += 1
            pair = ix[j]
            prev = result[j]
            mu = base[:, None, :] * np.exp(prev[:, 0, :, None] + prev[::-1, 1, :, None])
            score = np.nansum((obs[j, :, None, :] - mu) * mix, axis=2)
            step = .08 * np.clip(score / np.sqrt((base @ mix.T)), -3, 3)
            state[pair, 0] += step
            state[pair[::-1], 1] += step
            state[pair] = np.clip(state[pair], -1, 1)
            n[pair] += 1
        result[row] = state[ix[row]]
    label = str(weight).replace('.', '')
    return pd.DataFrame(result.reshape(len(d), -1), index=d.match_id,
                        columns=[f'cw{label}_{s}_{k}' for s in 'ha' for k in ('attack', 'allow')])
