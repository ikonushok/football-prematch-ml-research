"""Compare Poisson model families on identical result-only features."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='4'
os.environ.setdefault('MPLCONFIGDIR','/tmp/football_mpl')
import csv,json,sys,time,subprocess,importlib.metadata
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from src.final_history import build_base
from src.learner_families import fit_family,predict_family,AdditiveBasis
from run_v404_v407 import frame
from v3_oof import T,results
from v3_registry import register,control

ID='V516';OUT=results/ID

def run():
    start=time.perf_counter()
    if OUT.exists():raise FileExistsError(OUT)
    if control()!='V508W.fixed01':raise ValueError('Frozen control changed')
    d=pd.read_parquet(results/'V302/matches.parquet')
    if not d.match_id.is_unique or not (d.kickoff_utc<pd.Timestamp('2025-12-01')).all():raise ValueError('Invalid data membership')
    h=d.set_index('match_id');base=build_base(d);starts=pd.date_range('2025-03-01',periods=3,freq='3MS');frames=[];audit={}
    cols=list(base.columns);selected=[i for i,c in enumerate(cols) if '_ewma_' in c and any(k in c for k in ('goals_','corners_'))]
    if len(selected)!=8:raise ValueError('Expected eight EWMA basis features')
    families=('hist','lightgbm','catboost','xgboost','glm','gam')
    for i,cutoff in enumerate(starts,1):
        ids=h.index[h.is_core_match & (h.kickoff_utc>=cutoff) & (h.kickoff_utc<cutoff+pd.DateOffset(months=3))]
        training=h.index[h.availability_time<cutoff]
        if len(training.intersection(ids)):raise ValueError('Train/test overlap')
        output={n:pd.DataFrame(index=ids,columns=T,dtype=float) for n in families};times={n:0. for n in families}
        for target in T:
            y=h.loc[training,target].dropna();imp=SimpleImputer(strategy='median');X=imp.fit_transform(base.loc[y.index]);V=imp.transform(base.loc[ids])
            if X.shape[1]!=len(cols):raise ValueError('Empty training column changed dimensionality')
            scale=StandardScaler();xs=scale.fit_transform(X);vs=scale.transform(V);basis=AdditiveBasis().fit(xs,selected);gx=basis.transform(xs);gv=basis.transform(vs)
            for name in families:
                tick=time.perf_counter();print('F'+str(i),target,name,flush=True)
                train_x,test_x=(gx,gv) if name=='gam' else (xs,vs) if name=='glm' else (X,V)
                model=fit_family('poisson_glm' if name in ('glm','gam') else name,train_x,y.to_numpy(float))
                output[name][target]=predict_family(model,test_x);times[name]+=time.perf_counter()-tick
        if any(not np.isfinite(df.to_numpy()).all() or (df.to_numpy()<0).any() for df in output.values()):raise ValueError('Invalid predictions')
        frames.append(frame(i,output));audit[str(i)]={'train_rows':len(training),'test_rows':len(ids),'seconds_by_family':times}
    versions={k:importlib.metadata.version(k) for k in ('lightgbm','catboost','xgboost','scikit-learn')}
    register(ID,'Result-only Poisson learner families with matched iteration budgets',time.perf_counter()-start,{'folds':audit,'versions':versions,'config':'configs/v516.json','limits':'120 iterations for trees, GLM convergence not equal wall time; synthetic 3h availability; no external holdout'},frames,list(families),baseline='V508W.fixed01')

if __name__=='__main__':
    try:run()
    except BaseException as exc:
        OUT.mkdir(exist_ok=True);p=OUT/'run_status.json';p.write_text(json.dumps({'experiment_id':ID,'status':'failed','error':repr(exc)},indent=2)+'\n')
        log=ROOT/'experiments/experiment_log.csv'
        with log.open(newline='') as f:r=csv.DictReader(f);rows=list(r);fields=r.fieldnames
        if not any(row['experiment_id']==ID for row in rows):
            row=dict.fromkeys(fields,'');row.update(experiment_id=ID,hypothesis_id='V5-LEARNERS',status='failed',baseline_id='V508W.fixed01',validation_folds='F1-F3',feature_set='result-only Poisson learner families',model='multi-family',seed='42',artifact=str(p),notes=repr(exc))
            with log.open('a',newline='') as f:csv.DictWriter(f,fieldnames=fields).writerow(row)
        raise
    finally:subprocess.run([sys.executable,str(ROOT/'scripts/update_metrics_summary.py')],check=True)
