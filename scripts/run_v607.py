"""V607: multitask goals + fractional xG + shots under admitted availability.

Repeat of V507R4 after the owner availability decision of 2026-12-20
(docs/availability_ledger.md). Reuses V507R4 variant predictions, which are
leader-independent; restacks against the current leader and registers with
status completed. Hypothesis check: goals_xg / goals_xg_shots vs goals_only.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='4'
import csv,json,sys,time,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
import numpy as np
import pandas as pd
from run_v404_v407 import frame
from v3_oof import T,results
from v3_registry import register,control
from run_r11c import paired_macro_bootstrap

ID='V607';OUT=results/ID;SRC=results/'V507R4'
VARIANTS=('goals_only','goals_xg','goals_xg_shots')

def run():
    started=time.perf_counter()
    if OUT.exists() and (OUT/'run_status.json').exists():raise FileExistsError(OUT)
    if control()!='V605.fixed_blend':raise ValueError('Frozen control changed: '+str(control()))
    frames=[]
    for i in (1,2,3):
        saved=pd.read_parquet(SRC/f'F{i}.parquet')
        variants={}
        for name in VARIANTS:
            cols=[f'{name}__{t}' for t in T]
            pred=saved[cols].to_numpy(float)
            if not np.isfinite(pred).all() or (pred<0).any():raise ValueError('Invalid stored predictions: '+name)
            variants[name]=pd.DataFrame(pred,index=saved.index,columns=T)
        frames.append(frame(i,variants))
    register(ID,'Multitask goals with fractional xG quasi-deviance and shots under admitted availability',
             time.perf_counter()-started,
             {'config':'configs/v607.json','source':'V507R4 stored predictions (leader-independent), finite and nonnegative verified',
              'availability':'owner decision 2026-12-20; xG/shots admitted from match end',
              'scope':'same corner GLM in every variant; no independent holdout'},
             frames,list(VARIANTS),status='completed',baseline=control())
    saved=[pd.read_parquet(OUT/f'F{i}.parquet') for i in (1,2,3)]
    report=json.loads((OUT/'run_status.json').read_text())
    report['vs_own_base']={n:[paired_macro_bootstrap(saved,base='goals_only',candidate=n,block_days=b) for b in (7,14,28)] for n in ('goals_xg','goals_xg_shots')}
    (OUT/'run_status.json').write_text(json.dumps(report,indent=2,allow_nan=False,default=str)+'\n')

if __name__=='__main__':
    try:run()
    except BaseException as exc:
        OUT.mkdir(exist_ok=True);p=OUT/'run_status.json';p.write_text(json.dumps({'experiment_id':ID,'status':'failed','error':repr(exc)},indent=2)+'\n')
        log=ROOT/'experiments/experiment_log.csv'
        with log.open(newline='') as f:r=csv.DictReader(f);rows=list(r);fields=r.fieldnames
        if not any(row['experiment_id']==ID for row in rows):
            row=dict.fromkeys(fields,'');row.update(experiment_id=ID,hypothesis_id='V6-MULTITASK',status='failed',baseline_id=control(),validation_folds='F1-F3',feature_set='multitask goals xg shots',model='multitask poisson',seed='42',artifact=str(p),notes=repr(exc))
            with log.open('a',newline='') as f:csv.DictWriter(f,fieldnames=fields).writerow(row)
        raise
    finally:subprocess.run([sys.executable,str(ROOT/'scripts/update_metrics_summary.py')],check=True)
