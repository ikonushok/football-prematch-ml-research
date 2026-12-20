"""Compare activity ablations with the same three-model ensemble on F1-F3."""
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from v3_oof import T, h, results, stack_arrays
from v3_registry import control, register
from run_v404_v407 import frame

FAMILIES = ('hist', 'poisson_glm', 'median')
STARTS = pd.date_range('2024-12-01', periods=4, freq='3MS')


def components(position, activity):
    base = pd.read_parquet(results / 'V303' / 'full' / f'F{position}.parquet')
    enriched = pd.read_parquet(results / 'V408R1' / 'components' / 'activity' / f'F{position}.parquet')
    if not base.index.equals(enriched.index) or not base.index.is_unique:
        raise ValueError('Component IDs mismatch')
    return {family: (enriched if family in activity else base)[[family+'__'+t for t in T]].set_axis(T, axis=1) for family in FAMILIES}


def run():
    start = time.perf_counter()
    if control() != 'V407.full':
        raise ValueError('Frozen control changed')
    variants = {'base': (), 'hist_only': ('hist',), 'glm_only': ('poisson_glm',), 'both': ('hist', 'poisson_glm'), 'all': FAMILIES}
    frames = []
    for i in (1, 2, 3):
        outputs = {}
        for name, enabled in variants.items():
            prior, current = components(i-1, enabled), components(i, enabled)
            inner = prior['hist'].index[h.loc[prior['hist'].index, 'availability_time'] < STARTS[i]]
            outer = current['hist'].index
            if len(inner.intersection(outer)) or not (h.loc[inner,'availability_time'] < STARTS[i]).all():
                raise ValueError('Temporal overlap')
            y = h.loc[inner, T].to_numpy(float)
            train = np.stack([prior[f].loc[inner].to_numpy(float) for f in FAMILIES], axis=2)
            valid = np.stack([current[f].loc[outer].to_numpy(float) for f in FAMILIES], axis=2)
            pred = stack_arrays(train, valid, y)
            if not np.isfinite(pred).all() or (pred < 0).any():
                raise ValueError('Invalid predictions')
            outputs[name] = pd.DataFrame(pred, index=outer, columns=T)
        frames.append(frame(i, outputs))
    register('V408R2', 'Same ensemble activity component ablations', time.perf_counter()-start,
             {'spec':'configs/v408r2.json', 'caution':'Cached component predictions; no independent source availability verification'},
             frames, list(variants), status='partial', baseline='V407.full')


if __name__ == '__main__':
    run()
