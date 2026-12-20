"""Frozen recurrent model versus unordered and no-history controls."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='4'
import csv,json,sys,time,subprocess,resource
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from src.final_history import build_base
from src.match_sequences import build_match_sequences
from src.sequence_count import fit_sequence,predict_sequence,reverse_histories
from run_v404_v407 import frame,prediction
from v3_oof import T,results
from v3_registry import register,control
ID='V517';OUT=results/ID

def run():
    start=time.perf_counter()
    if OUT.exists():raise FileExistsError(OUT)
    if control()!='V508W.fixed01':raise ValueError('Frozen control changed')
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    d=pd.read_parquet(results/'V302/matches.parquet')
    if not d.match_id.is_unique or not (d.kickoff_utc<pd.Timestamp('2025-12-01')).all():raise ValueError('Invalid data membership')
    h=d.set_index('match_id');base=build_base(d);print('Building released sequences',flush=True)
    sequences=build_match_sequences(d,length=10);starts=pd.date_range('2025-03-01',periods=3,freq='3MS');frames=[];audit={}
    for i,cutoff in enumerate(starts,1):
        train=(d.availability_time<cutoff).to_numpy();evaluate=(d.is_core_match & (d.kickoff_utc>=cutoff) & (d.kickoff_utc<cutoff+pd.DateOffset(months=3))).to_numpy()
        if np.any(train & evaluate):raise ValueError('Train/test overlap')
        train_ids=pd.Index(d.match_id[train]);ids=pd.Index(d.match_id[evaluate]);leader=prediction('V508W.fixed01',i,ids)
        imp=SimpleImputer(strategy='median');scale=StandardScaler();X=scale.fit_transform(imp.fit_transform(base.loc[train_ids]));V=scale.transform(imp.transform(base.loc[ids]))
        if not np.isfinite(X).all() or not np.isfinite(V).all():raise ValueError('Nonfinite input')
        y=h.loc[train_ids,T].to_numpy(float);history_train=sequences[train];history_test=sequences[evaluate]
        variants={};losses={}
        for name,use_seq in [('sequence',True),('no_sequence',False)]:
            print('F'+str(i),name,'training',len(X),flush=True)
            model,loss=fit_sequence(X,history_train,y,use_sequence=use_seq,epochs=5,seed=42)
            pred=predict_sequence(model,V,history_test,use_sequence=use_seq);variants[name]=pd.DataFrame(pred,index=ids,columns=T);losses[name]=loss
            if use_seq:
                reverse=predict_sequence(model,V,reverse_histories(history_test),use_sequence=True)
                variants['reversed']=pd.DataFrame(reverse,index=ids,columns=T)
                variants['blend10']=pd.DataFrame(.9*leader+.1*pred,index=ids,columns=T)
        frames.append(frame(i,variants));audit[str(i)]={'train_rows':len(train_ids),'test_rows':len(ids),'losses':losses,'max_train_release':str(d.loc[train,'availability_time'].max())}
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
    register(ID,'Recurrent released match sequence vs no-history and reversed controls',time.perf_counter()-start,{'folds':audit,'peak_rss_bytes':rss,'torch_version':torch.__version__,'config':'configs/v517.json','limits':'synthetic 3h release, five fixed epochs, development only; optional PyTorch'},frames,list(variants),baseline='V508W.fixed01')

if __name__=='__main__':
    try:run()
    except BaseException as exc:
        OUT.mkdir(exist_ok=True);p=OUT/'run_status.json';p.write_text(json.dumps({'experiment_id':ID,'status':'failed','error':repr(exc)},indent=2)+'\n')
        log=ROOT/'experiments/experiment_log.csv'
        with log.open(newline='') as f:r=csv.DictReader(f);rows=list(r);fields=r.fieldnames
        if not any(row['experiment_id']==ID for row in rows):
            row=dict.fromkeys(fields,'');row.update(experiment_id=ID,hypothesis_id='V5-SEQUENCE',status='failed',baseline_id='V508W.fixed01',validation_folds='F1-F3',feature_set='released match sequence GRU',model='GRU',seed='42',artifact=str(p),notes=repr(exc))
            with log.open('a',newline='') as f:csv.DictWriter(f,fieldnames=fields).writerow(row)
        raise
    finally:subprocess.run([sys.executable,str(ROOT/'scripts/update_metrics_summary.py')],check=True)
