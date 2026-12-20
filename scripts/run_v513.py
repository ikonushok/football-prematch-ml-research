"""Shared Poisson tempo factor for goals and corners, frozen by temporal fold."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='4'
import csv,json,sys,time,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import PoissonRegressor
from src.final_history import build_base
from src.total_share import fit_total_share
from src.shared_tempo import SharedTempo
from run_v404_v407 import frame,prediction
from v3_oof import T,results
from v3_registry import register,control

ID='V513';OUT=results/ID

def run():
    start=time.perf_counter()
    if OUT.exists():raise FileExistsError(OUT)
    if control()!='V508W.fixed01':raise ValueError('Frozen control changed')
    d=pd.read_parquet(results/'V302/matches.parquet')
    if not d.match_id.is_unique or not (d.kickoff_utc<pd.Timestamp('2025-12-01')).all():raise ValueError('Invalid data membership')
    h=d.set_index('match_id');base=build_base(d);starts=pd.date_range('2025-03-01',periods=3,freq='3MS');frames=[];audit={}
    params=json.loads((ROOT/'configs/e011_protocol.json').read_text())['model']
    for i,cutoff in enumerate(starts,1):
        ids=h.index[h.is_core_match & (h.kickoff_utc>=cutoff) & (h.kickoff_utc<cutoff+pd.DateOffset(months=3))]
        train=h.index[h.availability_time<cutoff]
        if len(train.intersection(ids)):raise ValueError('Train/test overlap')
        X=base.loc[train];y=h.loc[train,T];totals=np.column_stack([y.iloc[:,0]+y.iloc[:,1],y.iloc[:,2]+y.iloc[:,3]])
        leader=prediction('V508W.fixed01',i,ids)
        estimates={};info={}
        for name,fixed in [('shared_equal',True),('shared_free',False)]:
            print('F'+str(i),name,'training',len(train),flush=True)
            model=SharedTempo(shared_loading=fixed).fit(X,totals);estimates[name]=model.predict(base.loc[ids]);info[name]=model.diagnostics
        imputer=SimpleImputer(strategy='median');scaler=StandardScaler()
        train_x=scaler.fit_transform(imputer.fit_transform(X));test_x=scaler.transform(imputer.transform(base.loc[ids]));parts=[]
        for j in (0,1):
            good=np.isfinite(totals[:,j]);model=PoissonRegressor(alpha=.01,max_iter=400,tol=1e-6)
            model.fit(train_x[good],totals[good,j]);parts.append(model.predict(test_x))
            if model.n_iter_>=400:raise RuntimeError('Separate total model failed to converge')
        estimates['separate']=np.column_stack(parts)
        allocations=[]
        for j,label in ((0,'goals'),(2,'corners')):
            targets=T[j:j+2];complete=np.isfinite(y[targets]).all(axis=1)
            print('F'+str(i),label,'allocation training',int(complete.sum()),flush=True)
            fitted=fit_total_share(X.loc[complete],y.loc[complete,targets],params,gbdt_only=True)
            allocations.append(fitted[1].predict_proba(base.loc[ids])[:,1])
        variants={}
        for name,total in estimates.items():
            pred=np.column_stack([total[:,0]*allocations[0],total[:,0]*(1-allocations[0]),total[:,1]*allocations[1],total[:,1]*(1-allocations[1])])
            if not np.isfinite(pred).all() or (pred<0).any():raise ValueError('Invalid prediction')
            variants[name]=pd.DataFrame(pred,index=ids,columns=T)
        variants['blend10']=pd.DataFrame(.9*leader+.1*variants['shared_free'].to_numpy(),index=ids,columns=T)
        frames.append(frame(i,variants));audit[str(i)]={'train_rows':len(train),'evaluation_rows':len(ids),'complete_totals':np.isfinite(totals).sum(axis=0).tolist(),'models':info}
    register(ID,'Shared latent Poisson tempo for goals and corners vs separate totals',time.perf_counter()-start,{'folds':audit,'config':'configs/v513.json','limits':'synthetic 3h result release, no independent holdout'},frames,list(variants),baseline='V508W.fixed01')

if __name__=='__main__':
    try:run()
    except BaseException as exc:
        OUT.mkdir(exist_ok=True);p=OUT/'run_status.json';p.write_text(json.dumps({'experiment_id':ID,'status':'failed','error':repr(exc)},indent=2)+'\n')
        log=ROOT/'experiments/experiment_log.csv'
        with log.open(newline='') as f:r=csv.DictReader(f);rows=list(r);fields=r.fieldnames
        if not any(row['experiment_id']==ID for row in rows):
            row=dict.fromkeys(fields,'');row.update(experiment_id=ID,hypothesis_id='V5-TEMPO',status='failed',baseline_id='V508W.fixed01',validation_folds='F1-F3',feature_set='shared goals and corners tempo',model='shared Poisson',seed='42',artifact=str(p),notes=repr(exc))
            with log.open('a',newline='') as f:csv.DictWriter(f,fieldnames=fields).writerow(row)
        raise
    finally:subprocess.run([sys.executable,str(ROOT/'scripts/update_metrics_summary.py')],check=True)
