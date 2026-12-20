"""V518: temporal feature selection and budget curves on inner windows.

All selection happens on a chronological inner window (the last month of each
fold's training period), never on F1-F3. Variants: default (all base features,
120 boosting iterations), selected (top-k features ranked by inner gain),
budget (inner-chosen iteration count), both. Selection stability across folds
is reported as top-k overlap.
"""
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
from sklearn.ensemble import HistGradientBoostingRegressor
from src.final_history import build_base
from run_v404_v407 import frame
from v3_oof import T,results
from v3_registry import register,control

ID='V518';OUT=results/ID
BUDGETS=(30,60,120,240)
TOPK=(10,20,40)


def fit_glm(Xs,y):
    m=PoissonRegressor(alpha=.01,max_iter=400,tol=1e-6)
    m.fit(Xs,y)
    if m.n_iter_>=400:raise RuntimeError('GLM failed to converge')
    return m


def run():
    start=time.perf_counter()
    if OUT.exists():raise FileExistsError(OUT)
    if control()!='V517.blend10':raise ValueError('Frozen control changed: '+str(control()))
    d=pd.read_parquet(results/'V302/matches.parquet')
    if not d.match_id.is_unique or not (d.kickoff_utc<pd.Timestamp('2025-12-01')).all():raise ValueError('Invalid data membership')
    h=d.set_index('match_id');base=build_base(d);starts=pd.date_range('2025-03-01',periods=3,freq='3MS')
    frames=[];audit={}
    for i,cutoff in enumerate(starts,1):
        ids=h.index[h.is_core_match & (h.kickoff_utc>=cutoff) & (h.kickoff_utc<cutoff+pd.DateOffset(months=3))]
        training=h.index[h.availability_time<cutoff]
        inner_split=cutoff-pd.DateOffset(months=1)
        inner=h.index[(h.availability_time>=inner_split)&(h.availability_time<cutoff)]
        past=h.index[h.availability_time<inner_split]
        if len(training.intersection(ids)) or len(inner.intersection(ids)):raise ValueError('Overlap')
        y_in=h.loc[inner,T].to_numpy(float)
        imp=SimpleImputer(strategy='median')
        Xt=imp.fit_transform(base.loc[training]);Vt=imp.transform(base.loc[ids])
        scale=StandardScaler();Xs=scale.fit_transform(Xt);Vs=scale.transform(Vt)
        # Inner ranking: absolute standardized GLM coefficients averaged over targets, fit on past only.
        coefs=np.zeros((len(T),Xs.shape[1]))
        for j,target in enumerate(T):
            y=h.loc[past,target].dropna()
            Xi=imp.transform(base.loc[y.index])
            si=StandardScaler();Xi=si.fit_transform(Xi)
            coefs[j]=np.abs(fit_glm(Xi,y.to_numpy(float)).coef_)
        rank=np.argsort(-coefs.mean(axis=0))
        # Evaluate candidate top-k on inner window with HistGBDT at default budget.
        inner_imp=imp.transform(base.loc[inner])
        inner_sc=scale.transform(inner_imp)
        k_choice={}
        for k in TOPK:
            cols=rank[:k]
            errs=[]
            for j,target in enumerate(T):
                m=HistGradientBoostingRegressor(loss='poisson',learning_rate=.08,max_iter=120,max_leaf_nodes=15,
                    min_samples_leaf=100,l2_regularization=1.,early_stopping=False,random_state=42)
                yp=h.loc[past,target].dropna()
                rows=training.get_indexer(yp.index)
                m.fit(Xs[rows][:,cols],yp.to_numpy(float))
                pred=m.predict(inner_sc[:,cols])
                errs.append(np.nanmean(np.abs(pred-y_in[:,j])))
            k_choice[k]=float(np.mean(errs))
        best_k=min(k_choice,key=k_choice.get)
        # Budget curve on inner with full features.
        b_choice={}
        for b in BUDGETS:
            errs=[]
            for j,target in enumerate(T):
                m=HistGradientBoostingRegressor(loss='poisson',learning_rate=.08,max_iter=b,max_leaf_nodes=15,
                    min_samples_leaf=100,l2_regularization=1.,early_stopping=False,random_state=42)
                yp=h.loc[past,target].dropna()
                Xi_rows=training.get_indexer(yp.index)
                m.fit(Xs[Xi_rows],yp.to_numpy(float))
                pred=m.predict(inner_sc)
                errs.append(np.nanmean(np.abs(pred-y_in[:,j])))
            b_choice[b]=float(np.mean(errs))
        best_b=min(b_choice,key=b_choice.get)
        # Outer predictions.
        output={}
        variants={'default':(np.arange(Xs.shape[1]),120),'selected':(rank[:best_k],120),
                  'budget':(np.arange(Xs.shape[1]),best_b),'both':(rank[:best_k],best_b)}
        for name,(cols,budget) in variants.items():
            out=pd.DataFrame(index=ids,columns=T,dtype=float)
            for j,target in enumerate(T):
                y=h.loc[training,target].dropna()
                rows=training.get_indexer(y.index)
                m=HistGradientBoostingRegressor(loss='poisson',learning_rate=.08,max_iter=budget,max_leaf_nodes=15,
                    min_samples_leaf=100,l2_regularization=1.,early_stopping=False,random_state=42)
                m.fit(Xs[rows][:,cols],y.to_numpy(float))
                pred=m.predict(Vs[:,cols])
                if not np.isfinite(pred).all() or (pred<0).any():raise ValueError('Invalid prediction')
                out[target]=pred
            output[name]=out
            print('F'+str(i),name,'done',flush=True)
        frames.append(frame(i,output))
        audit[str(i)]={'best_k':int(best_k),'k_choice':k_choice,'best_budget':int(best_b),'budget_choice':b_choice,
                       'top10':[int(c) for c in rank[:10]]}
    # Stability: overlap of top-10 sets across folds.
    top_sets=[set(audit[str(i)]['top10']) for i in (1,2,3)]
    inter=len(top_sets[0]&top_sets[1]&top_sets[2])
    audit['stability']={'top10_three_fold_intersection':inter,'top10_union':len(set().union(*top_sets))}
    for fr in frames:
        if np.allclose(fr.filter(like='selected__').values,fr.filter(like='default__').values):
            raise ValueError('Selection did not change predictions')
    register(ID,'Temporal feature selection and budget curves on inner windows',time.perf_counter()-start,
        {'folds':audit,'config':'configs/v518.json',
         'limits':'selection and budget chosen on chronological inner windows only, never on F1-F3; ranking by standardized GLM coefficients fit on the past part; '
                  'HistGBDT otherwise at fixed hyperparameters; synthetic 3h availability; no independent holdout'},
        frames,['selected','budget','both'],baseline='V517.blend10')


if __name__=='__main__':
    try:run()
    except BaseException as exc:
        OUT.mkdir(exist_ok=True);p=OUT/'run_status.json';p.write_text(json.dumps({'experiment_id':ID,'status':'failed','error':repr(exc)},indent=2)+'\n')
        log=ROOT/'experiments/experiment_log.csv'
        with log.open(newline='') as f:r=csv.DictReader(f);rows=list(r);fields=r.fieldnames
        if not any(row['experiment_id']==ID for row in rows):
            row=dict.fromkeys(fields,'');row.update(experiment_id=ID,hypothesis_id='V5-SELECT',status='failed',baseline_id='V517.blend10',validation_folds='F1-F3',feature_set='inner-window selection and budget',model='histgbdt poisson',seed='42',artifact=str(p),notes=repr(exc))
            with log.open('a',newline='') as f:csv.DictWriter(f,fieldnames=fields).writerow(row)
        raise
    finally:subprocess.run([sys.executable,str(ROOT/'scripts/update_metrics_summary.py')],check=True)
