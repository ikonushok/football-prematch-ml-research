"""Frozen total/share models for goals and corners on result-only histories."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='4'
import csv,json,sys,time,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.chdir(ROOT)
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from src.final_history import build_base
from src.total_share import fit_total_share,predict_total_share
from run_v404_v407 import frame,prediction
from v3_registry import register,control
from v3_oof import T,results

ID='V512R1';OUT=results/ID

def run():
    start=time.perf_counter()
    if OUT.exists():raise FileExistsError(OUT)
    if control()!='V417S1.eps1e5':raise ValueError('Frozen control changed')
    d=pd.read_parquet(results/'V302/matches.parquet')
    if not d.match_id.is_unique or not (d.kickoff_utc<pd.Timestamp('2025-12-01')).all():raise ValueError('canonical IDs or cutoff')
    h=d.set_index('match_id');base=build_base(d)
    if not base.index.is_unique or not base.index.equals(h.index):raise ValueError('Feature index mismatch')
    params=json.loads((ROOT/'configs/e011_protocol.json').read_text())['model']
    starts=pd.date_range('2025-03-01',periods=3,freq='3MS');frames=[];audit={}
    for i,cutoff in enumerate(starts,1):
        ids=h.index[h.is_core_match & (h.kickoff_utc>=cutoff) & (h.kickoff_utc<cutoff+pd.DateOffset(months=3))]
        ref=prediction('V417S1.eps1e5',i,ids)
        truth=h.loc[ids,T];train=h.availability_time<cutoff
        if len(h.index[train].intersection(ids)):raise ValueError('Train/test overlap')
        whole=np.zeros((len(ids),4));direct=np.zeros_like(whole);sizes={}
        for start_idx,label in ((0,'goals'),(2,'corners')):
            targets=T[start_idx:start_idx+2];y=h.loc[train,targets];valid=np.isfinite(y).all(axis=1);x=base.loc[y.index[valid]];y=y.loc[valid]
            if not (h.loc[y.index,'availability_time']<cutoff).all():raise ValueError('Unreleased labels')
            print('F'+str(i),label,'n',len(y),'fit total and allocation',flush=True)
            fitted=fit_total_share(x,y,params,gbdt_only=True)
            estimate=predict_total_share(fitted,base.loc[ids],target_columns=targets)['total_share_gbdt']
            whole[:,start_idx:start_idx+2]=estimate.to_numpy()
            for k,t in enumerate(targets):
                model=make_pipeline(SimpleImputer(strategy='median'),HistGradientBoostingRegressor(loss='poisson',early_stopping=False,**params))
                model.fit(x,y[t]);direct[:,start_idx+k]=model.predict(base.loc[ids])
            sizes[label]=len(y)
        if not np.isfinite(whole).all() or (whole<0).any():raise ValueError('Invalid prediction')
        goals=ref.to_numpy().copy();goals[:,:2]=whole[:,:2]
        corners=ref.to_numpy().copy();corners[:,2:]=whole[:,2:]
        variants={'joint':pd.DataFrame(whole,index=ids,columns=T),'goals_specialist':pd.DataFrame(goals,index=ids,columns=T),'corners_specialist':pd.DataFrame(corners,index=ids,columns=T),'matched_direct':pd.DataFrame(direct,index=ids,columns=T)}
        frames.append(frame(i,variants));audit[str(i)]={'train_cutoff':str(cutoff),'rows':len(ids),'train_complete_pairs':sizes,'max_release':str(h.loc[train,'availability_time'].max())}
    register(ID,'Result-only total/share goals and corners with matched independent-side control',time.perf_counter()-start,{'folds':audit,'config':'configs/v512r1.json','limits':'3h availability assumed; no external source or current match statistics'},frames,list(variants),baseline='V417S1.eps1e5')

if __name__=='__main__':
    try:run()
    except BaseException as exc:
        OUT.mkdir(exist_ok=True);p=OUT/'run_status.json';p.write_text(json.dumps({'experiment_id':ID,'status':'failed','error':repr(exc)},indent=2)+'\n')
        log=ROOT/'experiments/experiment_log.csv'
        with log.open(newline='') as f:r=csv.DictReader(f);rows=list(r);fields=r.fieldnames
        if not any(row['experiment_id']==ID for row in rows):
            row=dict.fromkeys(fields,'');row.update(experiment_id=ID,hypothesis_id='V5-TOTAL',status='failed',baseline_id='V417S1.eps1e5',validation_folds='F1-F3',feature_set='result-only total/share',model='poisson GBDT',seed='42',artifact=str(p),notes=repr(exc))
            with log.open('a',newline='') as f:csv.DictWriter(f,fieldnames=fields).writerow(row)
        raise
    finally:subprocess.run([sys.executable,str(ROOT/'scripts/update_metrics_summary.py')],check=True)
