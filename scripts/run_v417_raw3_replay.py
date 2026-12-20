"""Rebuild V407 from employer data using V401 component reconstruction."""
import hashlib
import json
import tempfile
import time
from pathlib import Path

import run_v401 as source

import numpy as np
import pandas as pd
import v3_features as features
from run_v403 import conditional_intensity
from run_v404_v407 import MODELS, matrix
from run_v402 import ROOT, add_diagnostic
from src.v3_blend import correction, joint
from src.v3_strength import graph_history, states, summaries
from v3_history import observations
from v3_oof import stack_arrays

T = source.T
FAMILIES = source.FAMILIES
OUT = ROOT / 'experiments/results/V417RAW3'


def run(experiment_id='V417RAW3', analytic_jac=False, compare_reference=True):
    global OUT
    OUT = ROOT / 'experiments/results' / experiment_id
    start_time = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=False)
    captured = []
    original_predict = source.predict

    def capture(*args, **kwargs):
        result = original_predict(*args, **kwargs)
        captured.append(result)
        return result

    source.predict = capture
    with tempfile.TemporaryDirectory(prefix='v417raw_') as tmp:
        source.OUT = Path(tmp) / 'V401'
        source.run()
    if len(captured) != 4:
        raise ValueError('Expected four component windows')

    filters = [('kickoff_utc', '<', pd.Timestamp('2025-12-01'))]
    opened, core = [pd.read_parquet(ROOT / f'data/{n}_matches.parquet', filters=filters) for n in ('open', 'core')]
    d = source.attach_fixed_result_availability(source.build_canonical_matches(opened, core), delay_hours=3).reset_index(drop=True)
    h = d.set_index('match_id')
    obs = observations(d)
    print('Rebuilding history states, summaries and graph', flush=True)
    tables = {'states': states(d, obs), 'summary': summaries(d, obs),
              'mNone': graph_history(d, obs[:, 0, :5] - obs[:, 1, :5],
                  [f'mNone_{k}' for k in ['g', 'c', 'xg', 'shots', 'sot']], None)}
    old_table = features.table
    features.table = lambda name: tables[name]
    folds = {}
    try:
        for f in (1, 2, 3):
            cutoff = source.STARTS[f]
            previous, current = captured[f-1], captured[f]
            prior_all = previous['hist'].index
            ix = prior_all[h.loc[prior_all, 'availability_time'] < cutoff]
            outer = current['hist'].index
            if len(ix.intersection(outer)) or not ix.is_unique or not outer.is_unique:
                raise ValueError('overlapping or duplicate IDs')
            y = h.loc[ix, T].to_numpy(float)
            a = np.stack([previous[k].loc[ix, T].to_numpy(float) for k in FAMILIES], axis=2)
            b = np.stack([current[k].loc[outer, T].to_numpy(float) for k in FAMILIES], axis=2)
            base_train = stack_arrays(a, a, y)
            base_outer = stack_arrays(a, b, y)
            predictions = {'V309': conditional_intensity(a, b, y)}
            for key, variant in ((317,'opponent'), (321,'joint'), (322,'tempoLeague')):
                block = features.dataset(key, f, ix, outer, y)[variant]
                x, z = block.loc[ix].to_numpy(float), block.loc[outer].to_numpy(float)
                keep = np.isfinite(x).any(0)
                predictions[f'V{key}'] = correction(y, base_train, base_outer, x[:, keep], z[:, keep])

            split = cutoff - pd.DateOffset(months=1)
            past = (h.loc[ix, 'availability_time'] < split).to_numpy()
            valid = (h.loc[ix, 'kickoff_utc'] >= split).to_numpy()
            if not past.any() or not valid.any() or h.loc[ix[past], 'availability_time'].max() >= h.loc[ix[valid], 'kickoff_utc'].min():
                raise ValueError('bad inner split')
            ay = y[past]
            at, av = a[past], a[valid]
            inner_base_train = stack_arrays(at, at, ay)
            inner_base_valid = stack_arrays(at, av, ay)
            inner_predictions = {'V309': conditional_intensity(at, av, ay)}
            for key, variant in ((317,'opponent'), (321,'joint'), (322,'tempoLeague')):
                block = features.dataset(key, f, ix, outer, y)[variant].loc[ix].to_numpy(float)
                keep = np.isfinite(block[past]).any(0)
                inner_predictions[f'V{key}'] = correction(ay, inner_base_train, inner_base_valid,
                                                           block[past][:, keep], block[valid][:, keep])
            x = np.stack([inner_predictions[k] for k in MODELS], axis=2)
            z = np.stack([predictions[k] for k in MODELS], axis=2)
            pred, weights = joint(y[valid], x, z, finite_difference_step=1e-5, analytic_jac=analytic_jac)
            ref = pd.read_parquet(ROOT / f'experiments/results/V417S1/F{f}.parquet')
            if not outer.equals(ref.index):
                raise ValueError('V407 ID mismatch')
            expected = ref[['eps1e5__'+t for t in T]].to_numpy(float)
            delta = np.max(np.abs(pred-expected), axis=0)
            print(f'F{f} max delta {delta}', flush=True)
            if compare_reference:
                np.testing.assert_allclose(pred, expected, rtol=0, atol=1e-6)
            pd.DataFrame(pred, index=outer, columns=T).to_parquet(OUT/f'F{f}.parquet')
            folds[f'F{f}'] = {'rows':len(outer), 'inner_rows':int(valid.sum()), 'max_delta':delta.tolist(), 'weights':weights}
    finally:
        features.table = old_table
    seconds = time.perf_counter()-start_time
    report = {'experiment_id':experiment_id,'status':'completed','baseline_id':'V417S1.eps1e5','folds':folds,
              'runtime_seconds':seconds,'scope':'One raw development replay with exploratory tolerance 1e-6, not the v4 1e-8 criterion; reads cached reference artifacts for assertions, not as prediction inputs; does not close V417',
              'input_hashes': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'configs/v417raw3.json', Path(__file__)]}}
    out = OUT/'run_status.json'
    out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    if experiment_id == 'V417RAW3':
        add_diagnostic('V417RAW3','V417S1.eps1e5','raw data V407 replay',seconds,str(out.relative_to(ROOT)),report['scope'])
    return report

if __name__ == '__main__':
    import csv
    import subprocess
    import sys
    try:
        run()
    except Exception as exc:
        if OUT.exists():
            artifact = OUT / 'run_status.json'
            artifact.write_text(json.dumps({'experiment_id':'V417RAW3', 'status':'failed', 'error':repr(exc)}, indent=2)+'\n')
            log = ROOT/'experiments/experiment_log.csv'
            with log.open(newline='') as stream:
                reader = csv.DictReader(stream)
                rows, fields = list(reader), reader.fieldnames
            if not any(row['experiment_id']=='V417RAW3' for row in rows):
                row = dict.fromkeys(fields, '')
                row.update(experiment_id='V417RAW3', hypothesis_id='V4-AUDIT', status='failed', baseline_id='V417S1.eps1e5',
                           validation_folds='F1-F3', feature_set='raw V407 replay', model='diagnostic', seed='42',
                           artifact=str(artifact.relative_to(ROOT)), notes=repr(exc))
                with log.open('a',newline='') as stream:
                    csv.DictWriter(stream,fieldnames=fields).writerow(row)
        raise
    finally:
        subprocess.run([sys.executable,str(ROOT/'scripts/update_metrics_summary.py')], check=True)

