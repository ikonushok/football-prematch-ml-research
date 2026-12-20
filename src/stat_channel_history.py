"""Point-in-time team history aggregates for unverified statistic channels.

Every aggregate is gated by availability_time < kickoff of the query match,
using the same release-window mechanics as src/final_history.build_base.
Channels are raw match statistics (e.g. sbox, sblk); their exact semantics are
not employer-confirmed, so features from this module are research-only.
"""
import numpy as np
import pandas as pd


def _mean(total, count):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / np.where(count > 0, count, 1), np.nan)


def _expanding_1d(keys, value, release, kickoff):
    """Per-key cumulative count and sum of finite values strictly before kickoff."""
    n = len(value)
    count = np.zeros(n)
    total = np.zeros(n)
    finite = np.isfinite(value)
    for rows in pd.Series(keys).groupby(keys, sort=False).indices.values():
        order = rows[np.argsort(release[rows], kind="stable")]
        pos = np.searchsorted(release[order], kickoff[rows], side="left")
        events = np.column_stack([finite[order], np.where(finite[order], value[order], 0.0)])
        cum = np.vstack([np.zeros((1, 2)), events.cumsum(axis=0)])
        count[rows] = cum[pos, 0]
        total[rows] = cum[pos, 1]
    return count, total


def _channel_values(matches, channel):
    values = pd.to_numeric(matches[channel + "_h"], errors="coerce").to_numpy(float)
    away = pd.to_numeric(matches[channel + "_a"], errors="coerce").to_numpy(float)
    if ((np.isfinite(values) & (values < 0)).any()) or ((np.isfinite(away) & (away < 0)).any()):
        raise ValueError(f"Negative values in channel {channel}")
    return values, away


def build_channel_history(matches, channels, ewma_half_life=45.0, shrinkage=10.0):
    """Return match-indexed feature frame with availability-gated aggregates.

    Per channel and side: overall team count/mean, venue-specific mean, and an
    EWMA with league-global prior shrinkage. All aggregates use only matches
    whose availability_time is strictly before the query kickoff.
    """
    required = ["match_id", "kickoff_utc", "availability_time", "home_team_id", "away_team_id"]
    if not set(required).issubset(matches) or not matches.match_id.is_unique:
        raise ValueError("Invalid match schema or duplicate IDs")
    if pd.isna(matches.kickoff_utc).any() or pd.isna(matches.availability_time).any() \
            or (matches.availability_time <= matches.kickoff_utc).any():
        raise ValueError("Availability must follow kickoff")
    if not np.isfinite(ewma_half_life) or ewma_half_life <= 0 or not np.isfinite(shrinkage) or shrinkage <= 0:
        raise ValueError("Positive finite half-life and shrinkage required")
    n = len(matches)
    ids = pd.Index(matches.match_id, name="match_id")
    t = matches.kickoff_utc.to_numpy(dtype="datetime64[ns]")
    a = matches.availability_time.to_numpy(dtype="datetime64[ns]")
    home = matches.home_team_id.to_numpy()
    away = matches.away_team_id.to_numpy()
    t_days = t.astype("int64") / 1e9 / 86400.0
    a_days = a.astype("int64") / 1e9 / 86400.0

    out = {}
    for channel in channels:
        v_home, v_away = _channel_values(matches, channel)

        # Overall team history: home appearance value is ch_h, away is ch_a.
        teams2 = np.r_[home, away]
        values2 = np.r_[v_home, v_away]
        release2 = np.tile(a, 2)
        kick2 = np.tile(t, 2)
        count, total = _expanding_1d(teams2, values2, release2, kick2)
        count_h, count_a = count[:n], count[n:]
        mean_h, mean_a = _mean(total[:n], count[:n]), _mean(total[n:], count[n:])
        out[f"{{S}}_ch_{channel}_n"] = (count_h, count_a)
        out[f"{{S}}_ch_{channel}_mean"] = (mean_h, mean_a)

        # Venue-specific history: home team's home matches, away team's away matches.
        venue_mean = {}
        for side, team_col, value in (("home", home, v_home), ("away", away, v_away)):
            c_v, s_v = _expanding_1d(team_col, value, a, t)
            venue_mean[side] = _mean(s_v, c_v)
        out[f"{{S}}_ch_{channel}_venue_mean"] = (venue_mean["home"], venue_mean["away"])

        # Global prior for EWMA shrinkage: expanding mean over all matches (both sides pooled).
        pooled = np.where(np.isfinite(v_home) & np.isfinite(v_away), (v_home + v_away) / 2,
                          np.where(np.isfinite(v_home), v_home, v_away))
        g_valid, g_total = _expanding_1d(np.zeros(n, dtype=int), pooled, a, t)
        with np.errstate(invalid="ignore", divide="ignore"):
            prior = np.where(g_valid > 0, g_total / np.where(g_valid > 0, g_valid, 1), np.nan)
        # No static fallback: any constant derived from the full sample would leak
        # future information into matches without prior history. Missing prior stays NaN.

        # EWMA per team with availability gating (same mechanics as team_ewma).
        rate = np.log(2.0) / ewma_half_life
        ewma = np.full((n, 2), np.nan)
        for side, team_col, value in (("home", home, v_home), ("away", away, v_away)):
            column = 0 if side == "home" else 1
            for _, rows in pd.Series(team_col).groupby(team_col, sort=False).indices.items():
                order = rows[np.argsort(a_days[rows], kind="stable")]
                hist_t, hist_a = t_days[order], a_days[order]
                pos = np.searchsorted(a_days[order], t_days[rows], side="left")
                valid = np.isfinite(value[order])
                origin = hist_t.min()
                weights = np.exp(rate * (hist_a - origin))
                sums = np.concatenate(([0.0], np.cumsum(np.where(valid, value[order], 0.0) * weights)))
                counts = np.concatenate(([0.0], np.cumsum(valid * weights)))
                decay = np.exp(-rate * (t_days[rows] - origin))[:, None]
                num = sums[pos] * decay + shrinkage * prior[rows][:, None]
                den = counts[pos] * decay + shrinkage
                ewma[rows, column] = (num / den)[:, 0]
        out[f"{{S}}_ch_{channel}_ewma"] = (ewma[:, 0], ewma[:, 1])

    result = {}
    for name, (home_values, away_values) in out.items():
        result[name.replace("{S}", "home")] = home_values
        result[name.replace("{S}", "away")] = away_values
    return pd.DataFrame(result, index=ids)


def opponent_relative(features, channels):
    """Own minus opponent aggregates for the channel mean features."""
    out = {}
    for channel in channels:
        own = features[f"home_ch_{channel}_mean"]
        opp = features[f"away_ch_{channel}_mean"]
        out[f"rel_ch_{channel}_mean"] = own - opp
    return pd.DataFrame(out, index=features.index)
