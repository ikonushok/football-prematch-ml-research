"""Execute original baseline Python cells in a fresh process, without editing the notebook.
December outputs stay in a private directory. No spring data is read.
"""
import argparse
import contextlib
import csv
import hashlib
import importlib.metadata as md
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Set limits before importing numeric libraries.
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = str(min(16, os.cpu_count() or 1))
sys.path.insert(0, str(ROOT))


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def json_write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def registry_schema(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        r = csv.DictReader(f); fields = r.fieldnames or []; rows = list(r)
    key = next((k for k in ('experiment_id', 'id', 'exp_id') if k in fields), None)
    if not key or 'status' not in fields or any(None in row for row in rows):
        raise ValueError('Unsupported registry schema; inspect header before running')
    hits = [r for r in rows if r[key] == 'E000']
    if len(hits) != 1:
        raise ValueError('Registry must contain exactly one E000 row')
    if hits[0]['status'].strip().lower() not in ('planned', 'blocked', 'blocked_environment', 'pending', 'not_run', 'not run', 'ready'):
        raise ValueError('E000 registry already has a non-planned status; inspect before rerun')
    return fields, rows, hits[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Check inputs/dependencies/registry only; no model fit')
    args = parser.parse_args()
    os.chdir(ROOT)
    import pandas as pd
    import numpy as np
    from src.count_metrics import count_metrics, TARGETS
    evidence = json.loads((ROOT/'docs/eda_evidence.json').read_text())
    # Only source files used by E000 need re-hashing now.
    for rel in ('README_RU.md', 'notebooks/take_home.ipynb', 'data/core_matches.parquet', 'data/open_matches.parquet'):
        p = ROOT/rel
        if digest(p) != evidence['files'][rel]['sha256']:
            raise ValueError(f'Original input hash mismatch: {rel}')
    if (ROOT/'data/spring/core_matches.parquet').exists():
        raise RuntimeError('Spring core exists; refuse original baseline reproduction to avoid spring read')
    versions = {name: md.version(name) for name in ('numpy', 'pandas', 'pyarrow', 'scikit-learn')}
    notebook = ROOT/'notebooks/take_home.ipynb'
    nb = json.loads(notebook.read_text())
    code = [compile(''.join(c['source']), f'{notebook}:cell_{i}', 'exec')
            for i,c in enumerate(nb['cells']) if c['cell_type'] == 'code']
    registry = ROOT/'experiments/experiment_log.csv'
    fields, rows, row = registry_schema(registry)
    result = ROOT/'experiments/results/E000'
    if result.exists():
        raise FileExistsError(f'{result} already exists; preserve evidence and inspect before rerun')
    print('Input hashes OK; original cells:', len(code), '; dependencies:', versions)
    print('Registry fields:', ', '.join(fields))
    if args.check:
        print('PREFLIGHT PASS — no training performed')
        return
    result.mkdir(parents=True, exist_ok=False)
    private = result/'holdout_private'; private.mkdir(mode=0o700)
    status = {'experiment_id': 'E000', 'status': 'running', 'execution_mode': 'unchanged Python cells in one fresh process, not Jupyter kernel execution',
              'versions': versions, 'python': sys.version, 'platform': platform.platform(), 'original_notebook_sha256': digest(notebook),
              'cutoff': '2025-12-01', 'holdout_end_exclusive': '2026-01-01', 'holdout_metrics': 'sealed; do not inspect until model lock',
              'leakage_verdict': 'HOLD; employer shift(1) timing ambiguity', 'spring_output': 'not tested'}
    json_write(result/'run_status.json', status)
    original_csv = registry.read_bytes()
    def set_registry(state):
        row['status'] = state
        # Keep existing metric fields unchanged (they must remain blank until unsealing).
        for key in ('runtime_seconds','wall_seconds','runtime_sec','runtime_s'):
            if key in row and 'wall_seconds' in status: row[key] = str(status['wall_seconds'])
        for key in ('artifact','artifact_path','result_path','results_path'):
            if key in row: row[key] = 'experiments/results/E000/run_status.json'
        for key in ('notes','comment'):
            if key in row:
                note = 'Original cells; holdout metrics sealed until model lock; timing risk HOLD.'
                if note not in row[key]: row[key] = (row[key] + '; ' + note).strip('; ')
        tmp = registry.with_suffix('.e000.tmp')
        with tmp.open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
        tmp.replace(registry)
    (result/'registry_before.csv').write_bytes(original_csv)
    set_registry('running')
    start = time.perf_counter()
    try:
        with (private/'execution.log').open('w', encoding='utf-8') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            ns = {'__name__': '__main__'}
            for cell in code:
                exec(cell, ns)
            # Original baseline uses open labels for its eight metrics and clip=0.01.
            # Unified metrics use core labels and fixed masks; original metrics preserved separately.
            truth = ns['dec'].set_index('match_id').loc[:, list(TARGETS)]
            pred = ns['p'].loc[:, list(TARGETS)]
            if len(truth) != 2211:
                raise ValueError('Unexpected December core count')
            metrics = count_metrics(truth, pred)
            json_write(private/'metrics.json', {'original_open_label_metrics': ns['res'], 'unified_core_label_metrics': metrics})
            # Keep prediction artifact separate; never used in development tuning.
            pred.rename(columns=lambda c: c.removesuffix('_90')).reset_index().to_parquet(private/'december_predictions.parquet', index=False)
        status.update(status='completed', wall_seconds=round(time.perf_counter()-start, 3),
                      peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform=='darwin' else 1024)),
                      prediction_rows=len(truth), original_metric_count=8, unified_metric_count=len(metrics),
                      notebook_unchanged=digest(notebook)==status['original_notebook_sha256'])
        json_write(result/'run_status.json', status)
        set_registry('completed')
    except BaseException as e:
        status.update(status='failed', wall_seconds=round(time.perf_counter()-start,3), error_type=type(e).__name__)
        with (private/'execution.log').open('a') as log:
            import traceback
            traceback.print_exc(file=log)
        json_write(result/'run_status.json', status)
        set_registry('failed')
        print('E000 FAILED; see run_status.json; private log may contain holdout data.')
        return 1
    print('E000 completed. Send only experiments/results/E000/run_status.json; do not open holdout_private.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
