"""Fit frozen score-driven team state parameters and compare development forecasts."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='4'
import csv,json,sys,time,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
import numpy as np
import pandas as pd
from src.final_history import build_base
from src.gas_count import prepare,predict_prepared,fit_prepared,njit
from run_v404_v407 import frame,prediction
from v3_oof import T,results
from v3_registry import register,control

ID='V508';OUT=results/ID

def run():
    start=time.perf_counter()
    if OUT.exists():raise FileExistsError(OUT)
    if control()!='V509.blend10':raise ValueError('Frozen control changed')
    d=pd.read_parquet(results/'V302/matches.parquet')
    if not d.match_id.is_unique or not (d.kickoff_utc<pd.Timestamp('2025-12-01')).all():raise ValueError('Invalid data membership')
    starts=pd.date_range('2025-03-01',periods=3,freq='3MS');frames=[];audit={}
    for i,cutoff in enumerate(starts,1):
        end=cutoff+pd.DateOffset(months=3);current=d.loc[d.kickoff_utc<end].copy().reset_index(drop=True)
        priors=build_base(current);idx=pd.Index(current.match_id,name='match_id')
        evalmask=(current.is_core_match & (current.kickoff_utc>=cutoff)).to_numpy();ids=idx[evalmask]
        leader=prediction('V509.blend10',i,ids)
        h=current.set_index('match_id');trainmask=((current.availability_time<cutoff) & (current.kickoff_utc>=cutoff-pd.Timedelta(days=730))).to_numpy()
        if set(idx[trainmask]) & set(ids) or not (current.loc[trainmask,'availability_time']<cutoff).all():raise ValueError('Training overlap')
        predictions={k:np.zeros((len(ids),4)) for k in ('fixed','optimized','season_reset','static')};detail={}
        for start_idx,family in ((0,'goals'),(2,'corners')):
            prepared=prepare(current,priors,family)
            # Optimizer sees only rows released before the fold cutoff.
            historical=current.loc[current.kickoff_utc<cutoff].copy().reset_index(drop=True)
            hpriors=priors.loc[historical.match_id];hp=prepare(historical,hpriors,family)
            hm=((historical.availability_time<cutoff)&(historical.kickoff_utc>=cutoff-pd.Timedelta(days=730))).to_numpy()
            print('F'+str(i),family,'training',int(hm.sum()),flush=True)
            fitted,fit_info=fit_prepared(hp,hm,season_reset=1.0)
            reset,reset_info=fit_prepared(hp,hm,season_reset=.7)
            for name,params,factor in [('fixed',[.08,.08,180.],1.),('optimized',fitted,1.),('season_reset',reset,.7),('static',[0.,0.,180.],1.)]:
                values=predict_prepared(prepared,params,factor)[evalmask]
                predictions[name][:,start_idx:start_idx+2]=values
            detail[family]={'optimized':fitted,'fit':fit_info,'season_reset':reset,'reset_fit':reset_info,'train_rows':int(hm.sum())}
        opt=predictions['optimized'];blend=.9*leader+.1*opt
        variants={name:pd.DataFrame(value,index=ids,columns=T) for name,value in predictions.items()}
        variants['blend10']=pd.DataFrame(blend,index=ids,columns=T)
        if any(not np.isfinite(v.to_numpy()).all() or (v.to_numpy()<0).any() for v in variants.values()):raise ValueError('Invalid predictions')
        frames.append(frame(i,variants));audit[str(i)]={'cutoff':str(cutoff),'rows':len(ids),'families':detail}
    register(ID,'Score-driven attack/defence fitted on historical Poisson likelihood',time.perf_counter()-start,{'folds':audit,'config':'configs/v508.json','numba_available':njit is not None,'limits':'synthetic 3h result release, historical-only fitted parameters, no independent holdout'},frames,list(variants),baseline='V509.blend10')

if __name__=='__main__':
    try:run()
    except BaseException as exc:
        OUT.mkdir(exist_ok=True);p=OUT/'run_status.json';p.write_text(json.dumps({'experiment_id':ID,'status':'failed','error':repr(exc)},indent=2)+'\n')
        log=ROOT/'experiments/experiment_log.csv'
        with log.open(newline='') as f:r=csv.DictReader(f);rows=list(r);fields=r.fieldnames
        if not any(row['experiment_id']==ID for row in rows):
            row=dict.fromkeys(fields,'');row.update(experiment_id=ID,hypothesis_id='V5-DYNAMICS',status='failed',baseline_id='V509.blend10',validation_folds='F1-F3',feature_set='estimated score driven process',model='dynamic Poisson',seed='42',artifact=str(p),notes=repr(exc))
            with log.open('a',newline='') as f:csv.DictWriter(f,fieldnames=fields).writerow(row)
        raise
    finally:subprocess.run([sys.executable,str(ROOT/'scripts/update_metrics_summary.py')],check=True)
