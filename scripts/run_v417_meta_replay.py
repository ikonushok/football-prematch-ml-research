"""Replay V407 stacking using registered V403 predictions; no raw-data claim."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from run_v402 import ROOT, add_diagnostic
from run_v404_v407 import MODELS, matrix
from v3_oof import T, h, joint

OUT = ROOT / 'experiments/results/V417M1'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=False)
    inputs = [ROOT / 'configs/v417m1.json']
    folds = {}
    for f in (1, 2, 3):
        inner_path = ROOT / f'experiments/results/V403/inner_F{f}.parquet'
        outer_path = ROOT / f'experiments/results/V403/outer_F{f}.parquet'
        reference_path = ROOT / f'experiments/results/V407/F{f}.parquet'
        inputs.extend([inner_path, outer_path, reference_path])
        inner, outer, reference = (pd.read_parquet(p) for p in (inner_path, outer_path, reference_path))
        if not inner.index.is_unique or not outer.index.is_unique or not outer.index.equals(reference.index):
            raise ValueError('duplicate or mismatched IDs')
        if len(inner.index.intersection(outer.index)):
            raise ValueError('overlapping inner and outer IDs')
        if not (h.loc[inner.index, 'availability_time'].max() < h.loc[outer.index, 'kickoff_utc'].min()):
            raise ValueError('inner labels unavailable at cutoff')
        prediction, weights = joint(h.loc[inner.index, T].to_numpy(float), matrix(inner), matrix(outer))
        expected = reference[['full__'+t for t in T]].to_numpy(float)
        if not np.isfinite(prediction).all() or (prediction < 0).any():
            raise ValueError('invalid predictions')
        delta = np.max(np.abs(prediction-expected), axis=0)
        np.testing.assert_allclose(prediction, expected, rtol=0, atol=1e-8)
        pd.DataFrame(prediction, index=outer.index, columns=T).to_parquet(OUT / f'F{f}.parquet')
        folds[f'F{f}'] = {'rows':len(outer), 'inner_rows':len(inner), 'max_abs_delta':delta.tolist(), 'weights':weights}
        print('F'+str(f), len(outer), delta.tolist(), flush=True)
    elapsed = time.perf_counter()-started
    report = {'experiment_id':'V417M1','status':'completed','baseline_id':'V407.full',
              'models':MODELS,'folds':folds,'inputs_sha256':{str(p.relative_to(ROOT)):sha(p) for p in inputs},
              'runtime_seconds':elapsed,'scope':'meta ensemble replay using saved V403 forecasts; not raw input or full V417',
              'independent_holdout':False}
    path = OUT / 'run_status.json'
    path.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    add_diagnostic('V417M1','V407.full','saved V403 meta ensemble replay',elapsed,str(path.relative_to(ROOT)),report['scope'])


if __name__ == '__main__':
    run()
