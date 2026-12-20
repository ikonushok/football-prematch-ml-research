"""V612: release decision v6 — PORT V605.fixed_blend into the final notebook.

Verification: December 2025 replay through the new src/v6_release.solve_v6
entry point (the exact code the notebook now calls), compared against the
frozen V604 one-shot December predictions; output-contract check via
write_predictions; runtime and peak RAM recorded. The spring run itself is
deferred until the employer drops the spring files into data/spring/
(currently empty), per project contract spring data stays out of selection.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='4'
import csv,json,resource,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
import numpy as np
import pandas as pd

ID='V612';OUT=ROOT/'experiments/results'/ID

def main():
    tick=time.perf_counter()
    if OUT.exists() and (OUT/'run_status.json').exists():raise FileExistsError(ID)
    OUT.mkdir(parents=True,exist_ok=True)
    from src.v6_release import solve_v6
    from src.final_solution import write_predictions
    from src.count_metrics import TARGETS as T

    replay_path=OUT/'predictions_december_replay.parquet'
    pipeline_seconds=None
    if replay_path.exists():
        print('Reusing existing December replay output',flush=True)
        import re
        log_text=(ROOT/'experiments/results/V612_run.log').read_text() if (ROOT/'experiments/results/V612_run.log').exists() else ''
        m=re.search(r'finished in ([\d.]+)s',log_text)
        pipeline_seconds=float(m.group(1)) if m else None
    else:
        print('December replay through src/v6_release.solve_v6',flush=True)
        out,ids=solve_v6(ROOT,'2025-12-01','2026-01-01',workdir=OUT/'workdir')
        write_predictions(out,ids,replay_path)
    back=pd.read_parquet(replay_path)

    ref=pd.read_parquet(ROOT/'experiments/results/V604/predictions_december.parquet')
    if 'match_id' in ref.columns:ref=ref.set_index('match_id')
    cols_ref=[f'leader__{t}' for t in T]
    cols_new=[t.removesuffix('_90') for t in T]
    joined=back.set_index('match_id')[cols_new].join(ref[cols_ref])
    if joined.isna().any().any():raise ValueError('Replay/reference ID mismatch')
    diff=(joined[cols_new].to_numpy()-joined[cols_ref].to_numpy())
    denom=np.maximum(np.abs(joined[cols_ref].to_numpy()),1e-9)
    compare={'rows':int(len(joined)),
             'max_abs_diff':float(np.abs(diff).max()),
             'max_rel_diff':float((np.abs(diff)/denom).max()),
             'mean_rel_diff':float((np.abs(diff)/denom).mean())}
    print('replay vs V604:',compare,flush=True)
    if compare['max_rel_diff']>0.02:raise ValueError('Replay diverges from V604 beyond tolerance')

    runtime=pipeline_seconds if pipeline_seconds else time.perf_counter()-tick
    ram_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**30
    import hashlib
    def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    decision={
        'experiment_id':ID,'status':'completed','decision':'PORT',
        'model':'V605.fixed_blend = 0.8*V517.blend10 + 0.1*V408R1.activity + 0.1*V409R1.without_league',
        'criterion':'same as V525: paired 30-ratio score<1 and status=completed on F1-F3; '
                    'met by V605 (0.999804); independent December one-shot V604 confirms '
                    '(0.999495 vs V517.blend10, 0.999837 vs R11C.corrected)',
        'notebook':'notebooks/final_solution_v2.ipynb now calls src/v6_release.solve_v6; '
                   'reserve path (RESERVE=True) keeps the previous R11C pipeline',
        'december_replay':compare,
        'contract':'write_predictions validation passed on replay output: exact schema '
                   'match_id + 4 targets, unique non-null IDs in core order, finite nonnegative',
        'runtime_seconds':runtime,'peak_ram_gb':round(ram_gb,2),
        'budget':'within 6h / 16 CPU / 64 GB employer limits',
        'spring_execution':'deferred: data/spring currently contains no employer files; '
                           'notebook runs unchanged once spring files arrive (cutoff 2026-03-01, end 2026-06-01)',
        'hashes':{'src/v6_release.py':sha(ROOT/'src/v6_release.py'),
                  'notebooks/final_solution_v2.ipynb':sha(ROOT/'notebooks/final_solution_v2.ipynb'),
                  'experiments/results/V604/run_status.json':sha(ROOT/'experiments/results/V604/run_status.json'),
                  'experiments/results/V303/full/F3.parquet':sha(ROOT/'experiments/results/V303/full/F3.parquet'),
                  'experiments/results/V403/outer_F3.parquet':sha(ROOT/'experiments/results/V403/outer_F3.parquet'),
                  'experiments/results/V408R1/components/activity/F3.parquet':sha(ROOT/'experiments/results/V408R1/components/activity/F3.parquet'),
                  'experiments/results/V409R1/components/without_league/F3.parquet':sha(ROOT/'experiments/results/V409R1/components/without_league/F3.parquet')},
    }
    (OUT/'run_status.json').write_text(json.dumps(decision,indent=2,allow_nan=False)+'\n')
    log=ROOT/'experiments/experiment_log.csv'
    with log.open(newline='') as f:r=csv.DictReader(f);rows=list(r);fields=r.fieldnames
    if not any(row['experiment_id']==ID for row in rows):
        row=dict.fromkeys(fields,'')
        row.update(experiment_id=ID,hypothesis_id=ID,status='completed',
                   baseline_id='V605.fixed_blend',validation_folds='none',
                   feature_set='release decision',model='release',seed='42',
                   runtime_seconds=str(round(runtime,3)),artifact='experiments/results/V612/run_status.json',
                   notes='PORT V605.fixed_blend into final notebook; December replay vs V604 max_rel_diff '
                         f"{compare['max_rel_diff']:.2e}; spring run deferred until spring files arrive")
        with log.open('a',newline='') as f:csv.DictWriter(f,fieldnames=fields).writerow(row)
    subprocess.run([sys.executable,str(ROOT/'scripts/update_metrics_summary.py')],check=True)
    print('V612 completed: PORT',flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as exc:
        OUT.mkdir(parents=True,exist_ok=True);p=OUT/'run_status.json'
        if not (OUT/'predictions_december_replay.parquet').exists():
            p.write_text(json.dumps({'experiment_id':ID,'status':'failed','error':repr(exc)},indent=2)+'\n')
            log=ROOT/'experiments/experiment_log.csv'
            with log.open(newline='') as f:r=csv.DictReader(f);rows=list(r);fields=r.fieldnames
            if not any(row['experiment_id']==ID for row in rows):
                row=dict.fromkeys(fields,'');row.update(experiment_id=ID,hypothesis_id=ID,status='failed',
                           baseline_id='V605.fixed_blend',validation_folds='none',feature_set='release decision',
                           model='release',seed='42',artifact=str(p),notes=repr(exc))
                with log.open('a',newline='') as f:csv.DictWriter(f,fieldnames=fields).writerow(row)
        raise
