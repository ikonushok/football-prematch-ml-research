"""Fixed-mask count metrics for temporal comparisons (not the employer's original code)."""
import hashlib

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_poisson_deviance

TARGETS = ('home_goals_90', 'away_goals_90', 'home_corners_90', 'away_corners_90')


def count_metrics(truth, predictions, epsilon=1e-9):
    """Both frames indexed by match_id; prediction coverage must be exact."""
    if not truth.index.is_unique or not predictions.index.is_unique:
        raise ValueError('Duplicate match IDs')
    if truth.index.hasnans or predictions.index.hasnans or set(truth.index) != set(predictions.index):
        raise ValueError('Missing, extra, or null prediction IDs')
    if tuple(predictions.columns) != TARGETS:
        raise ValueError('Wrong prediction schema')
    p = predictions.reindex(truth.index).to_numpy(dtype=float)
    y = truth.loc[:, list(TARGETS)].to_numpy(dtype=float)
    if not np.isfinite(p).all() or (p < 0).any():
        raise ValueError('Invalid predictions, including on unlabeled matches')
    mask = np.isfinite(y) & (y >= 0) & (y == np.floor(y))
    scores = {}
    def record(name, ok, value, **extra):
        ids = sorted(map(int, truth.index[ok]))
        scores[name] = {'value': float(value), 'n': len(ids),
                        'ids_sha256': hashlib.sha256('\n'.join(map(str, ids)).encode()).hexdigest(), **extra}
    for i, t in enumerate(TARGETS):
        ok = mask[:, i]
        if not ok.any(): raise ValueError(f'No eligible labels: {t}')
        record('MAE_' + t, ok, mean_absolute_error(y[ok, i], p[ok, i]))
        record('deviance_' + t, ok, mean_poisson_deviance(y[ok, i], np.maximum(p[ok, i], epsilon)),
               clipped_n=int((p[ok, i] < epsilon).sum()))
    for name, a, b in [('goals', 0, 1), ('corners', 2, 3)]:
        ok = mask[:, a] & mask[:, b]
        if not ok.any(): raise ValueError(f'No eligible pairs: {name}')
        record('MAE_total_' + name, ok, mean_absolute_error(y[ok, a] + y[ok, b], p[ok, a] + p[ok, b]))
    return scores
