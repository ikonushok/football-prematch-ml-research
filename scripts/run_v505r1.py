"""V505: attack-vs-defense interactions — additive, preset pairs, nonlinear.
Confirmed channels only (goals, xg, shots, sot, corners from V311 history and
the result-only base), so the experiment stays admissible. Same IDs, masks,
folds and learner budget across variants; league-level stability reported.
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
from run_r11c import count_metrics
from v3_oof import T,results
from v3_registry import register,control

ID='V505R1';OUT=results/ID
METRICS=('g','xg','shots','sot','c')


def history_frames():
    h=pd.read_parquet(results/'V311/history/summary.parquet')
    idx=h.index
    def s(regex):return h.filter(regex='^('+regex+')_')
    def pick(regex):
        frame_ = s(regex)
        return frame_[[c for c in frame_.columns if any(c.endswith('_' + m) for m in METRICS)]]
    return pick('mean'), pick('shrink')


def pairs_from(frame_):
    """Home attack feature times away defence feature for each metric channel."""
    out={}
    for m in METRICS:
        for stat in ('mean','shrink'):
            a=frame_[f'{stat}_h_{m}'];d=frame_[f'{stat}_a_{m}']
            out[f'pair_{stat}_{m}']=a*d
    return pd.DataFrame(out,index=frame_.index)


def run():
    start=time.perf_counter()
    if OUT.exists():raise FileExistsError(OUT)
    if control()!='V517.blend10':raise ValueError('Frozen control changed: '+str(control()))
    d=pd.read_parquet(results/'V302/matches.parquet')
    if not d.match_id.is_unique or not (d.kickoff_utc<pd.Timestamp('2025-12-01')).all():raise ValueError('Invalid data membership')
    h=d.set_index('match_id');base=build_base(d);starts=pd.date_range('2025-03-01',periods=3,freq='3MS')
    means,shrinks=history_frames()
    if not means.index.equals(h.index):raise ValueError('History index mismatch')
    additive=base.join(means).join(shrinks)
    pairs=pairs_from(pd.concat([means,shrinks],axis=1))
    with_pairs=additive.join(pairs)
    if with_pairs.columns.duplicated().any():raise ValueError('Duplicate columns')
    variants={'additive':additive,'pairs':with_pairs}
    frames=[];audit={};league_rows=[]
    for i,cutoff in enumerate(starts,1):
        ids=h.index[h.is_core_match & (h.kickoff_utc>=cutoff) & (h.kickoff_utc<cutoff+pd.DateOffset(months=3))]
        training=h.index[h.availability_time<cutoff]
        if len(training.intersection(ids)):raise ValueError('Train/test overlap')
        output={}
        for name,X in variants.items():
            out=pd.DataFrame(index=ids,columns=T,dtype=float)
            for target in T:
                y=h.loc[training,target].dropna()
                imp=SimpleImputer(strategy='median');Xt=imp.fit_transform(X.loc[y.index]);Vt=imp.transform(X.loc[ids])
                scale=StandardScaler();Xs=scale.fit_transform(Xt);Vs=scale.transform(Vt)
                model=PoissonRegressor(alpha=.01,max_iter=400,tol=1e-6);model.fit(Xs,y.to_numpy(float))
                if model.n_iter_>=400:raise RuntimeError('GLM failed to converge')
                pred=model.predict(Vs)
                if not np.isfinite(pred).all() or (pred<0).any():raise ValueError('Invalid prediction')
                out[target]=pred
            output[name]=out
            print('F'+str(i),name,'done',flush=True)
        out=pd.DataFrame(index=ids,columns=T,dtype=float)
        for target in T:
            y=h.loc[training,target].dropna()
            imp=SimpleImputer(strategy='median');Xt=imp.fit_transform(with_pairs.loc[y.index]);Vt=imp.transform(with_pairs.loc[ids])
            model=HistGradientBoostingRegressor(loss='poisson',learning_rate=.08,max_iter=120,max_leaf_nodes=15,
                min_samples_leaf=100,l2_regularization=1.,early_stopping=False,random_state=42)
            model.fit(Xt,y.to_numpy(float))
            pred=model.predict(Vt)
            if not np.isfinite(pred).all() or (pred<0).any():raise ValueError('Invalid prediction')
            out[target]=pred
        output['nonlinear']=out
        print('F'+str(i),'nonlinear done',flush=True)
        fr=frame(i,output);frames.append(fr)
        league=h.loc[ids,'league_id'].astype(str)
        for name in output:
            for lg,mask in league.groupby(league).groups.items():
                sub=fr.loc[mask]
                if len(sub)<200:continue
                mm=count_metrics(sub[list(T)],sub[[name+'__'+t for t in T]].set_axis(T,axis=1))
                league_rows.append({'fold':i,'league':lg,'rows':len(sub),'variant':name,
                                    'MAE_total_goals':mm['MAE_total_goals']['value'],'MAE_total_corners':mm['MAE_total_corners']['value']})
        audit[str(i)]={'train_rows':len(training),'test_rows':len(ids)}
    OUT.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(league_rows).to_csv(OUT/'league_stability.csv',index=False)
    for fr in frames:
        if np.array_equal(fr.filter(like='pairs__').values,fr.filter(like='additive__').values):
            raise ValueError('Interaction features did not change predictions')
    report={'folds':audit,'features':{n:int(X.shape[1]) for n,X in variants.items()},
            'pairs_added':int(pairs.shape[1]),'league_table':'league_stability.csv',
            'config':'configs/v505r1.json',
            'limits':'confirmed channels only (goals, xg, shots, sot, corners); GLM identical for additive/pairs; HistGBDT budget 120 iterations; synthetic 3h availability; no independent holdout'}
    register(ID,'R1: attack-defense interactions additive vs pairs vs nonlinear (column filter fixed)',time.perf_counter()-start,report,frames,['pairs','nonlinear'],baseline='V517.blend10')


if __name__=='__main__':
    try:run()
    except BaseException as exc:
        OUT.mkdir(exist_ok=True);p=OUT/'run_status.json';p.write_text(json.dumps({'experiment_id':ID,'status':'failed','error':repr(exc)},indent=2)+'\n')
        log=ROOT/'experiments/experiment_log.csv'
        with log.open(newline='') as f:r=csv.DictReader(f);rows=list(r);fields=r.fieldnames
        if not any(row['experiment_id']==ID for row in rows):
            row=dict.fromkeys(fields,'');row.update(experiment_id=ID,hypothesis_id='V5-INTERACT',status='failed',baseline_id='V517.blend10',validation_folds='F1-F3',feature_set='attack-defense interactions',model='poisson glm / histgbdt',seed='42',artifact=str(p),notes=repr(exc))
            with log.open('a',newline='') as f:csv.DictWriter(f,fieldnames=fields).writerow(row)
        raise
    finally:subprocess.run([sys.executable,str(ROOT/'scripts/update_metrics_summary.py')],check=True)
