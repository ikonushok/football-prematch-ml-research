"""V507: goals coupled with fractional xG and shots via multi-task quasi-deviance.

For each side, goals (Poisson deviance), xG (fractional Poisson quasi-deviance
with exact zero handling) and shots (Poisson deviance) share features in a
multi-task linear predictor model. Missing values disable only that channel's
loss. Variants: goals_only, goals_xg, goals_xg_shots. Corner predictions come
from the same corner GLM in every variant and are not affected by the coupling
(recorded explicitly). xG and shot publication times are unverified, so the
experiment is registered 'partial' (not eligible to become leader).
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
from src.final_history import build_base
from src.multitask_poisson import fit_multitask, predict_multitask, quasi_deviance
from run_v404_v407 import frame
from v3_oof import T,results
from v3_registry import register,control

ID='V507R4';OUT=results/ID
VARIANTS={'goals_only':(1.0,0.0,0.0),'goals_xg':(1.0,1.0,0.0),'goals_xg_shots':(1.0,1.0,1.0)}
STATS=('xg','shots')


def run():
    start=time.perf_counter()
    if OUT.exists():
        prev_p=OUT/'run_status.json'
        if prev_p.exists() and json.loads(prev_p.read_text()).get('status')!='failed':raise FileExistsError(OUT)
    if control()!='V517.blend10':raise ValueError('Frozen control changed: '+str(control()))
    d=pd.read_parquet(results/'V302/matches.parquet')
    if not d.match_id.is_unique or not (d.kickoff_utc<pd.Timestamp('2025-12-01')).all():raise ValueError('Invalid data membership')
    h=d.set_index('match_id');base=build_base(d);starts=pd.date_range('2025-03-01',periods=3,freq='3MS')
    summary=pd.read_parquet(results/'V311/history/summary.parquet')
    stat_cols=[c for c in summary.columns if c.startswith('mean_') and c.rsplit('_',1)[-1] in STATS]
    X=base.join(summary[stat_cols])
    if X.shape[1]!=base.shape[1]+len(stat_cols):raise ValueError('Feature column collision')
    frames=[];audit={}
    for i,cutoff in enumerate(starts,1):
        ids=h.index[h.is_core_match & (h.kickoff_utc>=cutoff) & (h.kickoff_utc<cutoff+pd.DateOffset(months=3))]
        training=h.index[h.availability_time<cutoff]
        if len(training.intersection(ids)):raise ValueError('Train/test overlap')
        output={name:pd.DataFrame(index=ids,columns=T,dtype=float) for name in VARIANTS}
        fit_info={}
        for j,(target,side) in enumerate(((T[0],'h'),(T[1],'a'))):
            Xtr=X.loc[training]
            y_g=h.loc[training,target].to_numpy(float)
            raw=d.set_index('match_id').loc[training]
            y_x=raw[f'xg_{side}'].to_numpy(float)
            y_s=raw[f'shots_{side}'].to_numpy(float)
            y_c=h.loc[training,T[2] if side=='h' else T[3]].to_numpy(float)
            imp=SimpleImputer(strategy='median');Xt=imp.fit_transform(Xtr);Vt=imp.transform(X.loc[ids])
            scale=StandardScaler();Xs=scale.fit_transform(Xt);Vs=scale.transform(Vt)
            # Corner GLM is identical in every variant.
            cg=np.isfinite(y_c)
            cm=PoissonRegressor(alpha=.01,max_iter=400,tol=1e-6).fit(Xs[cg],y_c[cg])
            corner_pred=cm.predict(Vs)
            if not np.isfinite(corner_pred).all():
                raise ValueError('corner_pred not finite: side=%s n_iter=%s coef_finite=%s Vs_finite=%s'%(side,cm.n_iter_,bool(np.isfinite(cm.coef_).all()),bool(np.isfinite(Vs).all())))
            corner_col=T[2] if side=='h' else T[3]
            for name,weights in VARIANTS.items():
                model=fit_multitask(Xs,[y_g,y_x,y_s],weights,l2=1.0)
                preds=predict_multitask(model,Vs)
                output[name][target]=preds[0]
                output[name][corner_col]=corner_pred
                # Training contribution of each channel: mean normalized quasi-deviance under fitted means.
                train_mu=predict_multitask(model,Xs)
                contrib=[]
                for ch,mu in zip((y_g,y_x,y_s),train_mu):
                    m=np.isfinite(ch)
                    contrib.append(float(np.mean(quasi_deviance(ch[m],mu[m]))/ch[m].mean()))
                fit_info.setdefault(name,{})[target]={'nit':model['nit'],'norm_means':model['norm_means'],
                    'train_normalized_deviance':contrib,'weights':list(weights)}
        for name in VARIANTS:
            arr=output[name].to_numpy()
            bad={c:(int((~np.isfinite(output[name][c])).sum()),int((output[name][c]<0).sum())) for c in T}
            if not np.isfinite(arr).all() or (arr<0).any():raise ValueError('Invalid prediction in fold %d variant %s: (nan,negative) per target=%s'%(i,name,bad))
        frames.append(frame(i,output))
        audit[str(i)]={'train_rows':len(training),'test_rows':len(ids),'fits':fit_info}
        print('F'+str(i),'done',flush=True)
    # Coupling must change goal predictions (corner columns stay equal by construction).
    for fr in frames:
        for name in ('goals_xg','goals_xg_shots'):
            if np.allclose(fr.filter(like=name+'__home_goals').values,fr.filter(like='goals_only__home_goals').values):
                raise ValueError('Coupling did not change goal predictions')
    log=ROOT/'experiments/experiment_log.csv'
    with log.open(newline='') as f:
        r=csv.DictReader(f);rows=[row for row in r if row['experiment_id']!=ID];fields=r.fieldnames
    with log.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    register(ID,'Multi-task goals with fractional xG quasi-deviance and shots',time.perf_counter()-start,
        {'folds':audit,'config':'configs/v507r4.json',
         'limits':'xG and shot publication times unverified; status partial (not eligible for leader change); '
                  'losses scale-normalized per channel; corner GLM identical across variants; synthetic 3h availability; no independent holdout'},
        frames,list(VARIANTS),status='partial',baseline='V517.blend10')


if __name__=='__main__':
    try:run()
    except BaseException as exc:
        OUT.mkdir(exist_ok=True);p=OUT/'run_status.json';p.write_text(json.dumps({'experiment_id':ID,'status':'failed','error':repr(exc)},indent=2)+'\n')
        log=ROOT/'experiments/experiment_log.csv'
        with log.open(newline='') as f:r=csv.DictReader(f);rows=list(r);fields=r.fieldnames
        if not any(row['experiment_id']==ID for row in rows):
            row=dict.fromkeys(fields,'');row.update(experiment_id=ID,hypothesis_id='V5-GOALS',status='failed',baseline_id='V517.blend10',validation_folds='F1-F3',feature_set='goals xg shots multitask',model='multitask quasi-deviance GLM',seed='42',artifact=str(p),notes=repr(exc))
            with log.open('a',newline='') as f:csv.DictWriter(f,fieldnames=fields).writerow(row)
        raise
    finally:subprocess.run([sys.executable,str(ROOT/'scripts/update_metrics_summary.py')],check=True)
