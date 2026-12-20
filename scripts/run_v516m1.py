"""Evaluate fixed small GAM contributions to the current leader."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='4'
import csv,json,sys,time,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
import numpy as np
import pandas as pd
from run_v404_v407 import frame,prediction
from v3_oof import T,results
from v3_registry import register,control
ID='V516M1';OUT=results/ID

def run():
    start=time.perf_counter()
    if OUT.exists():raise FileExistsError(OUT)
    if control()!='V508W.fixed01':raise ValueError('Frozen control changed')
    frames=[]
    for i in (1,2,3):
        data=pd.read_parquet(results/'V516'/f'F{i}.parquet');ids=data.index
        if not ids.is_unique:raise ValueError('Duplicate IDs')
        leader=prediction('V508W.fixed01',i,ids);gam=data[['gam__'+t for t in T]].to_numpy(float)
        variants={f'w{int(100*w):02d}':pd.DataFrame((1-w)*leader+w*gam,index=ids,columns=T) for w in (.01,.05,.1)}
        frames.append(frame(i,variants))
    register(ID,'Fixed additive Poisson mixtures with current leader',time.perf_counter()-start,{'config':'configs/v516m1.json','limits':'model chosen after development results, fixed weights; no independent holdout'},frames,list(variants),baseline='V508W.fixed01')

if __name__=='__main__':
    try:run()
    except BaseException as exc:
        OUT.mkdir(exist_ok=True);p=OUT/'run_status.json';p.write_text(json.dumps({'experiment_id':ID,'status':'failed','error':repr(exc)},indent=2)+'\n')
        log=ROOT/'experiments/experiment_log.csv'
        with log.open(newline='') as f:r=csv.DictReader(f);rows=list(r);fields=r.fieldnames
        if not any(row['experiment_id']==ID for row in rows):
            row=dict.fromkeys(fields,'');row.update(experiment_id=ID,hypothesis_id='V5-LEARNERS',status='failed',baseline_id='V508W.fixed01',validation_folds='F1-F3',feature_set='fixed additive Poisson mixtures',model='ensemble',seed='42',artifact=str(p),notes=repr(exc))
            with log.open('a',newline='') as f:csv.DictWriter(f,fieldnames=fields).writerow(row)
        raise
    finally:subprocess.run([sys.executable,str(ROOT/'scripts/update_metrics_summary.py')],check=True)
