"""Leakage and mechanics tests for stat channel history aggregates."""
import numpy as np
import pandas as pd
import pytest

from src.stat_channel_history import build_channel_history, opponent_relative


def frame(rows):
    return pd.DataFrame(rows, columns=[
        "match_id", "kickoff_utc", "availability_time",
        "home_team_id", "away_team_id", "sbox_h", "sbox_a"])


def test_future_match_does_not_affect_earlier_kickoff():
    d = frame([
        [1, "2025-01-01 10:00", "2025-01-01 13:00", "A", "B", 5.0, 2.0],
        [2, "2025-01-02 10:00", "2025-01-02 13:00", "A", "C", 9.0, 1.0],
        [3, "2025-01-03 10:00", "2025-01-03 13:00", "A", "D", 7.0, 3.0],
    ])
    d["kickoff_utc"] = pd.to_datetime(d.kickoff_utc)
    d["availability_time"] = pd.to_datetime(d.availability_time)
    f = build_channel_history(d, ["sbox"])
    before = f.loc[f.index <= 2].copy()
    d.loc[d.match_id == 3, "sbox_h"] = 999.0
    f2 = build_channel_history(d, ["sbox"])
    pd.testing.assert_frame_equal(before, f2.loc[f2.index <= 2])


def test_unavailable_result_excluded():
    # Match 1 becomes available only after match 2 kickoff -> must not count.
    d = frame([
        [1, "2025-01-01 10:00", "2025-01-02 12:00", "A", "B", 5.0, 2.0],
        [2, "2025-01-02 10:00", "2025-01-02 13:00", "A", "C", 9.0, 1.0],
    ])
    d["kickoff_utc"] = pd.to_datetime(d.kickoff_utc)
    d["availability_time"] = pd.to_datetime(d.availability_time)
    f = build_channel_history(d, ["sbox"])
    assert np.isnan(f.loc[2, "home_ch_sbox_mean"])
    assert f.loc[2, "home_ch_sbox_n"] == 0


def test_first_match_uses_prior_not_nan_free_crash():
    d = frame([
        [1, "2025-01-01 10:00", "2025-01-01 13:00", "A", "B", np.nan, 2.0],
        [2, "2025-01-02 10:00", "2025-01-02 13:00", "A", "C", 9.0, 1.0],
    ])
    d["kickoff_utc"] = pd.to_datetime(d.kickoff_utc)
    d["availability_time"] = pd.to_datetime(d.availability_time)
    f = build_channel_history(d, ["sbox"])
    assert np.isfinite(f.loc[2, "home_ch_sbox_ewma"])


def test_opponent_relative_sign():
    d = frame([
        [1, "2025-01-01 10:00", "2025-01-01 13:00", "A", "B", 5.0, 2.0],
        [2, "2025-01-02 10:00", "2025-01-02 13:00", "A", "B", 9.0, 1.0],
        [3, "2025-01-03 10:00", "2025-01-03 13:00", "B", "A", 4.0, 6.0],
    ])
    d["kickoff_utc"] = pd.to_datetime(d.kickoff_utc)
    d["availability_time"] = pd.to_datetime(d.availability_time)
    f = build_channel_history(d, ["sbox"])
    rel = opponent_relative(f, ["sbox"])
    assert np.isclose(rel.loc[3, "rel_ch_sbox_mean"],
                      f.loc[3, "home_ch_sbox_mean"] - f.loc[3, "away_ch_sbox_mean"])


def test_negative_values_rejected():
    d = frame([[1, "2025-01-01 10:00", "2025-01-01 13:00", "A", "B", -1.0, 2.0]])
    d["kickoff_utc"] = pd.to_datetime(d.kickoff_utc)
    d["availability_time"] = pd.to_datetime(d.availability_time)
    with pytest.raises(ValueError):
        build_channel_history(d, ["sbox"])


def test_multitask_gradient_and_zero_xg():
    import numpy as np
    from src.multitask_poisson import fit_multitask, quasi_deviance
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4))
    y1 = rng.poisson(1.5, size=200).astype(float)
    y2 = rng.uniform(0, 3, size=200) ** 1.3
    y2[:20] = 0.0
    y3 = y1.copy()
    y3[:15] = np.nan  # missing shots on some rows
    model = fit_multitask(X, [y1, y2, y3], [1.0, 1.0, 0.5], l2=1.0)
    obj = model["_objective"]
    k, width = model["_shape"]
    beta = rng.normal(scale=0.05, size=k * width)
    f0, g0 = obj(beta)
    num = np.zeros_like(beta)
    eps = 1e-6
    for i in range(len(beta)):
        e = np.zeros_like(beta); e[i] = eps
        num[i] = (obj(beta + e)[0] - obj(beta - e)[0]) / (2 * eps)
    assert np.max(np.abs(g0 - num)) < 1e-5
    # Zero fractional observations must contribute finite positive deviance and not NaN.
    mu = np.full(20, 0.5)
    d = quasi_deviance(np.zeros(20), mu)
    assert np.all(np.isfinite(d)) and np.all(d > 0)


def test_ekf_filter_no_leakage_and_modes_differ():
    import numpy as np, pandas as pd
    from src.state_space_count import filter_states
    rng = np.random.default_rng(1)
    n = 300
    home = rng.integers(0, 20, size=n)
    away = rng.integers(0, 20, size=n)
    t0 = pd.Timestamp('2024-01-01').value
    kick = np.array([t0 + i * 86400 * 10**9 for i in range(n)], dtype='datetime64[ns]')
    release = kick + np.timedelta64(3, 'h')
    yh = rng.poisson(1.4, size=n).astype(float)
    ya = rng.poisson(1.1, size=n).astype(float)
    m1 = filter_states(home, away, kick, release, yh, ya, 0.002, 0.001, bivariate=True)
    yh2 = yh.copy(); yh2[-1] = 99.0  # future result changed
    m2 = filter_states(home, away, kick, release, yh2, ya, 0.002, 0.001, bivariate=True)
    np.testing.assert_allclose(m1[0][:-1], m2[0][:-1], atol=1e-10)
    mi = filter_states(home, away, kick, release, yh, ya, 0.002, 0.001, bivariate=False)
    assert not np.allclose(m1[0], mi[0])
    assert np.all(m1[0] > 0) and np.all(m1[1] > 0)
