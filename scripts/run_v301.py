"""Rebuild development predictions without touching v2 or historical caches."""
from run_r11c import folds, root, TARGETS
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


def digest(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(8388608), b''):
            h.update(block)
        return h.hexdigest()


def run():
    start = time.perf_counter()
    ref = Path('experiments/results/R11C')
    out = ref.parent / 'V301'
    if (out/'run_status.json').exists():
        out = out / time.strftime('repeat_%Y%m%d_%H%M%S')
    out.mkdir(exist_ok=True)
    files = [ref / 'run_status.json', *sorted(ref.glob('F*.parquet')),
             *sorted(Path('configs').glob('*.json')), *sorted(Path('src').glob('*.py')),
             Path('scripts/run_r11c.py'), Path('scripts/run_v301.py'),
             *(Path('data') / (name+'.parquet') for name in ('core_matches','open_matches','feed1_events'))]
    manifest = {str(f): digest(f) for f in files}
    lock = out / 'manifest.json'
    if lock.exists():
        if json.loads(lock.read_text()) != manifest:
            raise ValueError('V301 manifest mismatch')
    else:
        with lock.open('x') as f:
            json.dump(manifest, f, indent=2)
    weights = json.loads((ref / 'run_status.json').read_text())['selection']
    result = dict(experiment_id='V301', status='failed', seed=42, delay_hours=3,
                  tolerance=1e-8, folds={}, manifest_sha256=digest(lock))
    seen = set()
    print(out, flush=True)
    print('Rebuilding R11C from raw development inputs', flush=True)
    try:
        for fid, frame, selected, columns, d, cutoff in folds():
            expected = pd.read_parquet(ref / (fid+'.parquet'))
            pd.testing.assert_index_equal(frame.index, expected.index)
            if not frame.index.is_unique or seen.intersection(frame.index):
                raise ValueError('duplicate match')
            seen.update(frame.index)
            pd.testing.assert_frame_equal(frame[expected.columns[:5]], expected.iloc[:,:5], check_exact=True)
            if not (d.availability_time == d.kickoff_utc + pd.Timedelta(hours=3)).all():
                raise ValueError('delay mismatch')
            train = d.loc[d.availability_time < cutoff]
            if train.match_id.isin(frame.index).any():
                raise ValueError('training overlap')
            audit = result['folds'][fid] = dict(n=len(frame), cutoff=str(cutoff),
                train_n=len(train), max_release=str(train.availability_time.max()),
                train_hash=hashlib.sha256(pd.util.hash_pandas_object(
                    train[['match_id','availability_time']],index=False).values.tobytes()).hexdigest(),
                features=columns, weights=selected, prediction_delta={}, weight_delta={})
            for t in TARGETS:
                w = weights[fid][t]
                if w.keys() != selected[t].keys():
                    raise ValueError('components mismatch')
                audit['weight_delta'][t] = max(abs(w[k]-selected[t][k]) for k in w)
                col = 'corrected__'+t
                delta = np.abs(frame[col].to_numpy()-expected[col].to_numpy())
                if not np.isfinite(delta).all():
                    raise ValueError('invalid predictions')
                audit['prediction_delta'][t] = float(delta.max())
                if max(audit['weight_delta'][t], delta.max()) > 1e-8:
                    raise ValueError(f'{fid} {t} mismatch')
            frame.to_parquet(out / (fid+'.parquet'))
            print(fid, len(frame), audit['prediction_delta'], flush=True)
        if set(result['folds']) != {'F1','F2','F3'} or len(seen)!=29090:
            raise ValueError('incomplete replay')
        if any(digest(f)!=manifest[str(f)] for f in files):
            raise ValueError('inputs changed')
        result['status']='completed'
    except Exception as exc:
        result['error']=repr(exc)
        raise
    finally:
        result['runtime_seconds']=time.perf_counter()-start
        (out/'run_status.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    run()
