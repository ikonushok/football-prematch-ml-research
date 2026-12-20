"""State-space filtering of team goal intensities via an extended Kalman filter.

Per-team latent state x_u = (attack, defence) in log space. Between updates
states random-walk with covariance Q * dt; at result release (strictly before a
later kickoff) released observations update states via EKF. Predictions for a
match use only states after absorbing matches with availability_time < kickoff,
never future smoothing. Variants:
- independent: diagonal per-team covariance (attack and defence uncorrelated),
  home and away goal processes updated via separate per-team scalar EKF steps;
- bivariate: full per-team covariance including attack-defence cross terms and
  joint 4-dimensional updates coupling both sides of a match.
"""
from math import lgamma

import numpy as np


def filter_states(home, away, kickoff, release, y_home, y_away, q_a, q_d, offdiag=0.0,
                  bivariate=True, base_home=1.5, base_away=1.2, init_sd=0.15):
    """Run EKF filter. Returns (mu_home, mu_away, loglik).

    q_a, q_d: process noise variance per day. offdiag: initial cross-correlation
    coefficient in (-1, 1) (used in bivariate mode).
    """
    n = len(home)
    if abs(offdiag) >= 1.0 or q_a < 0 or q_d < 0:
        raise ValueError("Invalid filter parameters")
    teams = np.concatenate([home, away])
    _, inv = np.unique(teams, return_inverse=True)
    nt = inv.max() + 1 if n else 0
    ix = inv.reshape(-1, 2)
    home_i, away_i = ix[:, 0], ix[:, 1]
    t_ns = np.asarray(kickoff, dtype='datetime64[ns]').astype('int64')
    a_ns = np.asarray(release, dtype='datetime64[ns]').astype('int64')
    day_ns = 8.64e13

    order_rel = np.argsort(a_ns, kind='stable')
    order_kick = np.argsort(t_ns, kind='stable')
    released_rel = a_ns[order_rel]

    x = np.zeros((nt, 2))
    p0 = np.array([[init_sd ** 2, offdiag * init_sd ** 2], [offdiag * init_sd ** 2, init_sd ** 2]])
    p = np.tile(p0, (nt, 1, 1))
    last_t = np.full(nt, -1e30)
    mu_h_out = np.empty(n)
    mu_a_out = np.empty(n)
    loglik = 0.0
    cursor = 0

    for i in order_kick:
        t = t_ns[i]
        while cursor < n and released_rel[cursor] < t:
            j = order_rel[cursor]
            cursor += 1
            h, a = int(home_i[j]), int(away_i[j])
            dt_h = max(0.0, (a_ns[j] - last_t[h]) / day_ns)
            dt_a = max(0.0, (a_ns[j] - last_t[a]) / day_ns)
            last_t[h] = a_ns[j]
            last_t[a] = a_ns[j]
            for u, dt in ((h, dt_h), (a, dt_a)):
                p[u, 0, 0] += q_a * dt
                p[u, 1, 1] += q_d * dt
            yh, ya = y_home[j], y_away[j]
            if np.isfinite(yh) and np.isfinite(ya):
                mu_h = np.exp(np.clip(np.log(base_home) + x[h, 0] - x[a, 1], -6, 3))
                mu_a = np.exp(np.clip(np.log(base_away) + x[a, 0] - x[h, 1], -6, 3))
                if bivariate:
                    P = np.zeros((4, 4))
                    P[:2, :2] = p[h]
                    P[2:, 2:] = p[a]
                    xs = np.array([x[h, 0], x[h, 1], x[a, 0], x[a, 1]])
                    mu = np.array([mu_h, mu_a])
                    J = np.array([[mu_h, -mu_h, 0.0, 0.0], [0.0, 0.0, mu_a, -mu_a]])
                    S = J @ P @ J.T + np.diag([max(mu_h, 1e-6), max(mu_a, 1e-6)])
                    K = P @ J.T @ np.linalg.inv(S)
                    xs_new = xs + K @ (np.array([yh, ya]) - mu)
                    Pn = P - K @ J @ P
                    Pn = 0.5 * (Pn + Pn.T)
                    p[h] = Pn[:2, :2]
                    p[a] = Pn[2:, 2:]
                    x[h] = xs_new[:2]
                    x[a] = xs_new[2:]
                else:
                    # Separate per-team scalar updates, cross terms forced to zero.
                    for u, obs, mu_o, row in ((h, yh, mu_h, np.array([mu_h, 0.0])),
                                              (h, ya, mu_a, np.array([0.0, -mu_a])),
                                              (a, ya, mu_a, np.array([mu_a, 0.0])),
                                              (a, yh, mu_h, np.array([0.0, -mu_h]))):
                        P1 = p[u]
                        S = float(row @ P1 @ row) + max(mu_o, 1e-6)
                        K = (P1 @ row) / S
                        x[u] = x[u] + K * (obs - mu_o)
                        Pn = P1 - np.outer(K, row @ P1)
                        p[u] = np.diag(np.diag(Pn))
                loglik += (yh * np.log(mu_h) - mu_h - lgamma(yh + 1.0)) if yh >= 0 else 0.0
                loglik += (ya * np.log(mu_a) - mu_a - lgamma(ya + 1.0)) if ya >= 0 else 0.0
        for u in (int(home_i[i]), int(away_i[i])):
            dt = max(0.0, (t - last_t[u]) / day_ns)
            p[u, 0, 0] += q_a * dt
            p[u, 1, 1] += q_d * dt
            last_t[u] = t
        mu_h_out[i] = np.exp(np.clip(np.log(base_home) + x[home_i[i], 0] - x[away_i[i], 1], -6, 3))
        mu_a_out[i] = np.exp(np.clip(np.log(base_away) + x[away_i[i], 0] - x[home_i[i], 1], -6, 3))
    return mu_h_out, mu_a_out, loglik
