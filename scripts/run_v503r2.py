"""Presence indicators vs numeric values on identical rows: separate coverage from content."""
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
from run_v404_v407 import frame
from run_r11c import count_metrics
from v3_oof import T,results
from v3_registry import register,control

ID='V503R2';OUT=results/ID
SLICES=[('lt5',lambda n:n<5),('5_19',lambda n:(n>=5)&(n<20)),('ge20',lambda n:n>=20)]


def presence_table(base):
    """Binary availability indicators: counts > 0, other columns finite."""
    ind={}
    for c in base.columns:
        x=base[c]
        if c.endswith('_n') or c.endswith('_history_matches'):
            ind['has_'+c]=(pd.to_numeric(x,errors='coerce')>0).astype(float)
        else:
            ind['has_'+c]=pd.to_numeric(x,errors='coerce').notna().astype(float)
    p=pd.DataFrame(ind,index=base.index)
    keep=p.nunique(dropna=False)>1
    return p.loc[:,keep],sorted(p.columns[~keep])


def run():
    start=time.perf_counter()
    if OUT.exists():raise FileExistsError(OUT)
    if control()!='V517.blend10':raise ValueError('Frozen control changed: '+str(control()))
    d=pd.read_parquet(results/'V302/matches.parquet')
    if not d.match_id.is_unique or not (d.kickoff_utc<pd.Timestamp('2025-12-01')).all():raise ValueError('Invalid data membership')
    h=d.set_index('match_id');base=build_base(d);starts=pd.date_range('2025-03-01',periods=3,freq='3MS')
    presence,dropped=presence_table(base)
    if not len(presence.columns):raise ValueError('No non-constant presence indicators')
    pv=presence.to_numpy(float)
    if not np.isin(pv,[0.,1.]).all() or (pv.std(axis=0)<=0).any():raise ValueError('Presence table is not binary or has a constant column')
    both=base.join(presence)
    if both.columns.duplicated().any():raise ValueError('Duplicate columns in combined encoding')
    encodings={'numeric':base,'presence':presence,'both':both}
    frames=[];audit={};slice_rows=[]
    for i,cutoff in enumerate(starts,1):
        ids=h.index[h.is_core_match & (h.kickoff_utc>=cutoff) & (h.kickoff_utc<cutoff+pd.DateOffset(months=3))]
        training=h.index[h.availability_time<cutoff]
        if len(training.intersection(ids)):raise ValueError('Train/test overlap')
        output={}
        for name,X in encodings.items():
            out=pd.DataFrame(index=ids,columns=T,dtype=float)
            for target in T:
                y=h.loc[training,target].dropna()
                imp=SimpleImputer(strategy='median');Xt=imp.fit_transform(X.loc[y.index]);Vt=imp.transform(X.loc[ids])
                scale=StandardScaler();Xs=scale.fit_transform(Xt);Vs=scale.transform(Vt)
                model=PoissonRegressor(alpha=.01,max_iter=400,tol=1e-6)
                model.fit(Xs,y.to_numpy(float))
                if model.n_iter_>=400:raise RuntimeError('GLM failed to converge')
                pred=model.predict(Vs)
                if not np.isfinite(pred).all() or (pred<0).any():raise ValueError('Invalid prediction')
                out[target]=pred
            output[name]=out
            print('F'+str(i),name,'done',flush=True)
        for name in encodings:
            if name!='numeric' and np.allclose(output[name].to_numpy(),output['numeric'].to_numpy()):raise ValueError('Encoding did not change predictions')
        fr=frame(i,output);frames.append(fr)
        hist=base.loc[ids,'home_history_matches']
        for sname,mask_fn in SLICES:
            m=mask_fn(hist.to_numpy())
            sub=fr[m]
            for name in output:
                mm=count_metrics(sub[list(T)],sub[[name+'__'+t for t in T]].set_axis(T,axis=1))
                row={'fold':i,'slice':sname,'rows':int(m.sum()),'variant':name}
                row.update({k:v['value'] for k,v in mm.items() if k.startswith('MAE')})
                slice_rows.append(row)
        audit[str(i)]={'train_rows':len(training),'test_rows':len(ids)}
    OUT.mkdir(parents=True,exist_ok=True)
    slices=pd.DataFrame(slice_rows);slices.to_csv(OUT/'slice_metrics.csv',index=False)
    report={'folds':audit,'features':{n:int(X.shape[1]) for n,X in encodings.items()},
            'presence_added_to_both':int(presence.shape[1]),'constant_presence_indicators_dropped':dropped,
            'dropped_constant_count':len(dropped),'slice_table':'slice_metrics.csv',
            'config':'configs/v503r2.json','predecessor':'V503 failed on a pre-fit sanity check; V503R1 computed all folds but crashed before registration because the results directory did not exist before saving slice_metrics.csv',
            'limits':'GLM learner identical across encodings; comparison isolates encoding, not model class; synthetic 3h availability; no independent holdout'}
    register(ID,'Presence indicators vs numeric history values on identical rows',time.perf_counter()-start,report,frames,['presence','both'],baseline='V517.blend10')


if __name__=='__main__':
    try:run()
    except BaseException as exc:
        OUT.mkdir(exist_ok=True);p=OUT/'run_status.json';p.write_text(json.dumps({'experiment_id':ID,'status':'failed','error':repr(exc)},indent=2)+'\n')
        log=ROOT/'experiments/experiment_log.csv'
        with log.open(newline='') as f:r=csv.DictReader(f);rows=list(r);fields=r.fieldnames
        if not any(row['experiment_id']==ID for row in rows):
            row=dict.fromkeys(fields,'');row.update(experiment_id=ID,hypothesis_id='V5-DATA',status='failed',baseline_id='V517.blend10',validation_folds='F1-F3',feature_set='presence vs numeric encodings',model='poisson glm',seed='42',artifact=str(p),notes=repr(exc))
            with log.open('a',newline='') as f:csv.DictWriter(f,fieldnames=fields).writerow(row)
        raise
    finally:subprocess.run([sys.executable,str(ROOT/'scripts/update_metrics_summary.py')],check=True)
