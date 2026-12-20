"""Compare compound-Poisson corner regression to matched Poisson control."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='4'
import csv,json,sys,time,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
import numpy as np
import pandas as pd
from src.final_history import build_base
from src.compound_poisson import CompoundCount,side_features
from run_v404_v407 import frame,prediction
from v3_oof import T,results
from v3_registry import register,control

ID='V511';OUT=results/ID

def run():
    start=time.perf_counter()
    if OUT.exists():raise FileExistsError(OUT)
    if control()!='V508W.fixed01':raise ValueError('Frozen control changed')
    d=pd.read_parquet(results/'V302/matches.parquet')
    if not d.match_id.is_unique or not (d.kickoff_utc<pd.Timestamp('2025-12-01')).all():raise ValueError('Invalid data membership')
    h=d.set_index('match_id');base=build_base(d);starts=pd.date_range('2025-03-01',periods=3,freq='3MS');frames=[];audit={}
    for i,cutoff in enumerate(starts,1):
        ids=h.index[h.is_core_match & (h.kickoff_utc>=cutoff) & (h.kickoff_utc<cutoff+pd.DateOffset(months=3))]
        train=h.index[h.availability_time<cutoff]
        if len(train.intersection(ids)):raise ValueError('Train/evaluation overlap')
        leader=prediction('V508W.fixed01',i,ids)
        X=pd.concat([side_features(base.loc[train],'home'),side_features(base.loc[train],'away')],ignore_index=True)
        y=np.r_[h.loc[train,'home_corners_90'].to_numpy(float),h.loc[train,'away_corners_90'].to_numpy(float)]
        test_home=side_features(base.loc[ids],'home');test_away=side_features(base.loc[ids],'away')
        preds={};details={}
        for name,cluster in [('poisson',False),('compound',True)]:
            print('F'+str(i),name,'training observations',int(np.isfinite(y).sum()),flush=True)
            model=CompoundCount(cluster=cluster).fit(X,y);out=leader.copy()
            out[:,2]=model.predict(test_home);out[:,3]=model.predict(test_away)
            preds[name]=out;details[name]=model.diagnostics
        blend=.9*leader+.1*preds['compound']
        variants={'poisson':pd.DataFrame(preds['poisson'],index=ids,columns=T),'compound':pd.DataFrame(preds['compound'],index=ids,columns=T),'blend10':pd.DataFrame(blend,index=ids,columns=T)}
        frames.append(frame(i,variants));audit[str(i)]={'train_rows':len(train),'evaluation_rows':len(ids),'cutoff':str(cutoff),'models':details}
    register(ID,'Compound Poisson geometric corner expectations vs matched Poisson',time.perf_counter()-start,{'folds':audit,'config':'configs/v511.json','limits':'synthetic 3h result release, geometric cluster parameter is a distributional hypothesis, no independent holdout'},frames,list(variants),baseline='V508W.fixed01')

if __name__=='__main__':
    try:run()
    except BaseException as exc:
        OUT.mkdir(exist_ok=True);p=OUT/'run_status.json';p.write_text(json.dumps({'experiment_id':ID,'status':'failed','error':repr(exc)},indent=2)+'\n')
        log=ROOT/'experiments/experiment_log.csv'
        with log.open(newline='') as f:r=csv.DictReader(f);rows=list(r);fields=r.fieldnames
        if not any(row['experiment_id']==ID for row in rows):
            row=dict.fromkeys(fields,'');row.update(experiment_id=ID,hypothesis_id='V5-CORNERS',status='failed',baseline_id='V508W.fixed01',validation_folds='F1-F3',feature_set='compound Poisson geometric corners',model='compound Poisson',seed='42',artifact=str(p),notes=repr(exc))
            with log.open('a',newline='') as f:csv.DictWriter(f,fieldnames=fields).writerow(row)
        raise
    finally:subprocess.run([sys.executable,str(ROOT/'scripts/update_metrics_summary.py')],check=True)
