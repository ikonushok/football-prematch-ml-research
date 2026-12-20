"""Select a small dynamic-model contribution on earlier nested forecasts."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='4'
import csv,json,sys,time,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
import numpy as np
import pandas as pd
from src.final_history import build_base
from src.gas_count import prepare,predict_prepared,fit_prepared
from src.structural_poisson import StructuralPoisson,predict_structural_counts
from src.hierarchical_penalties import estimate_block_ridges
from src.v3_blend import joint,errors
from run_v404_v407 import frame,matrix,prediction
from v3_oof import T,h,results
from v3_registry import register,control

ID='V508W';OUT=results/ID

def run():
    start=time.perf_counter()
    if OUT.exists():raise FileExistsError(OUT)
    if control()!='V509.blend10':raise ValueError('Frozen control changed')
    d=pd.read_parquet(results/'V302/matches.parquet');starts=pd.date_range('2025-03-01',periods=3,freq='3MS');frames=[];audit={}
    for i,cutoff in enumerate(starts,1):
        inner=pd.read_parquet(results/'V403'/f'inner_F{i}.parquet');outer=pd.read_parquet(results/'V403'/f'outer_F{i}.parquet')
        kt=h.loc[inner.index,'kickoff_utc'];split=kt.min()+pd.Timedelta(days=15)
        learn=(h.loc[inner.index,'availability_time']<split).to_numpy();valid=(kt>=split).to_numpy()
        if learn.sum()<100 or valid.sum()<100 or h.loc[inner.index[learn],'availability_time'].max()>=kt[valid].min():raise ValueError('Invalid nested time split')
        x=matrix(inner);y=h.loc[inner.index,T].to_numpy(float);base_inner,w0=joint(y[learn],x[learn],x[valid],finite_difference_step=1e-5)
        historical_cutoff=cutoff-pd.DateOffset(months=3)
        train=d.loc[d.availability_time<historical_cutoff].copy();valid_ids=inner.index[valid]
        if train.availability_time.max()>=h.loc[valid_ids,'kickoff_utc'].min():raise ValueError('Structural training overlap')
        valid_matches=d.set_index('match_id').loc[valid_ids].reset_index()
        models=[];penalties={}
        for family in ('goals','corners'):
            r,_=estimate_block_ridges(train,family);penalties[family]=r
            models.append(StructuralPoisson(block_ridges=r,max_iter=400).fit(train,family=family))
        eb_inner=predict_structural_counts(models,valid_matches).loc[valid_ids,T].to_numpy(float)
        leader_inner=.9*base_inner+.1*eb_inner
        upto=h.loc[valid_ids,'kickoff_utc'].max()+pd.Timedelta(nanoseconds=1)
        hist=d.loc[d.kickoff_utc<upto].copy().reset_index(drop=True);priors=build_base(hist)
        history=hist.loc[hist.kickoff_utc<historical_cutoff].copy().reset_index(drop=True);hpriors=priors.loc[history.match_id]
        training_mask=((history.availability_time<historical_cutoff)&(history.kickoff_utc>=historical_cutoff-pd.Timedelta(days=730))).to_numpy()
        dynamic_inner=np.zeros((len(valid_ids),4));parameters={}
        ids=pd.Index(hist.match_id);positions=ids.get_indexer(valid_ids)
        if (positions<0).any():raise ValueError('Nested match IDs missing')
        for j,family in ((0,'goals'),(2,'corners')):
            print('F'+str(i),family,'nested optimization',flush=True)
            prepared_train=prepare(history,hpriors,family);p,diag=fit_prepared(prepared_train,training_mask)
            prepared_all=prepare(hist,priors,family);dynamic_inner[:,j:j+2]=predict_prepared(prepared_all,p)[positions]
            parameters[family]={'params':p,'fit':diag}
        outer_leader=prediction('V509.blend10',i,outer.index);outer_dynamic=prediction('V508.optimized',i,outer.index)
        normal=np.maximum(errors(y[valid],leader_inner),1e-8);grid=[0.,.01,.025,.05,.1,.2]
        scores={weight:float((errors(y[valid],(1-weight)*leader_inner+weight*dynamic_inner)/normal).mean()) for weight in grid}
        chosen=min(grid,key=lambda v:(scores[v],v));pred=(1-chosen)*outer_leader+chosen*outer_dynamic
        a=np.stack([leader_inner,dynamic_inner],axis=2);b=np.stack([outer_leader,outer_dynamic],axis=2)
        target,w=joint(y[valid],a,b,finite_difference_step=1e-5)
        fixed=.99*outer_leader+.01*outer_dynamic
        variants={'global':pd.DataFrame(pred,index=outer.index,columns=T),'per_target':pd.DataFrame(target,index=outer.index,columns=T),'fixed01':pd.DataFrame(fixed,index=outer.index,columns=T)}
        frames.append(frame(i,variants));audit[str(i)]={'inner_weight_rows':int(learn.sum()),'inner_eval_rows':int(valid.sum()),'train_rows':len(train),'gas_params':parameters,'grid':scores,'chosen':chosen,'weights':w,'inner_base_weights':w0,'eb_penalties':penalties}
    register(ID,'Nested dynamic model integration with empirical Bayes leader',time.perf_counter()-start,{'folds':audit,'config':'configs/v508w.json','limits':'synthetic 3h result availability, no independent holdout'},frames,list(variants),baseline='V509.blend10')

if __name__=='__main__':
    try:run()
    except BaseException as exc:
        OUT.mkdir(exist_ok=True);p=OUT/'run_status.json';p.write_text(json.dumps({'experiment_id':ID,'status':'failed','error':repr(exc)},indent=2)+'\n')
        log=ROOT/'experiments/experiment_log.csv'
        with log.open(newline='') as f:r=csv.DictReader(f);rows=list(r);fields=r.fieldnames
        if not any(row['experiment_id']==ID for row in rows):
            row=dict.fromkeys(fields,'');row.update(experiment_id=ID,hypothesis_id='V5-DYNAMICS',status='failed',baseline_id='V509.blend10',validation_folds='F1-F3',feature_set='nested score-driven ensemble',model='dynamic Poisson',seed='42',artifact=str(p),notes=repr(exc))
            with log.open('a',newline='') as f:csv.DictWriter(f,fieldnames=fields).writerow(row)
        raise
    finally:subprocess.run([sys.executable,str(ROOT/'scripts/update_metrics_summary.py')],check=True)
