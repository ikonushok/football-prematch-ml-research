"""Tune hierarchical-model contribution on a strictly earlier validation window."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='4'
import csv,json,sys,time,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
import numpy as np
import pandas as pd
from src.structural_poisson import StructuralPoisson,predict_structural_counts
from src.hierarchical_penalties import estimate_block_ridges
from src.v3_blend import joint,errors
from run_v404_v407 import frame,matrix,prediction
from v3_oof import T,h,results
from v3_registry import register,control

ID='V509W';OUT=results/ID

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
        x=matrix(inner);y=h.loc[inner.index,T].to_numpy(float)
        base_inner,w0=joint(y[learn],x[learn],x[valid],finite_difference_step=1e-5)
        train=d.loc[d.availability_time<cutoff-pd.DateOffset(months=3)]
        valid_matches=d.set_index('match_id').loc[inner.index[valid]].reset_index()
        if train.availability_time.max()>=valid_matches.kickoff_utc.min():raise ValueError('Structural training overlap')
        models=[];penalties={}
        for family in ('goals','corners'):
            r,_=estimate_block_ridges(train,family);penalties[family]=r
            print('F'+str(i),family,'nested train',len(train),flush=True)
            models.append(StructuralPoisson(block_ridges=r,max_iter=400).fit(train,family=family))
        eb_inner=predict_structural_counts(models,valid_matches).loc[inner.index[valid],T].to_numpy(float)
        eb_outer=prediction('V509.empirical_bayes',i,outer.index)
        base_outer=prediction('V417S1.eps1e5',i,outer.index)
        normal=np.maximum(errors(y[valid],base_inner),1e-8)
        grid=[0.,.05,.1,.2,.3]
        scores={weight:float((errors(y[valid],(1-weight)*base_inner+weight*eb_inner)/normal).mean()) for weight in grid}
        chosen=min(grid,key=lambda v:(scores[v],v))
        pred=(1-chosen)*base_outer+chosen*eb_outer
        ai=np.stack([base_inner,eb_inner],axis=2);ao=np.stack([base_outer,eb_outer],axis=2)
        per_target,w=joint(y[valid],ai,ao,finite_difference_step=1e-5)
        variants={'global':pd.DataFrame(pred,index=outer.index,columns=T),'per_target':pd.DataFrame(per_target,index=outer.index,columns=T)}
        frames.append(frame(i,variants));audit[str(i)]={'inner_weight_rows':int(learn.sum()),'inner_eval_rows':int(valid.sum()),'structural_train_rows':len(train),'penalties':penalties,'grid':scores,'chosen':chosen,'weights':w,'inner_base_weights':w0}
    register(ID,'Hierarchical contribution selected on nested chronological forecasts',time.perf_counter()-start,{'folds':audit,'config':'configs/v509w.json','limits':'synthetic +3h result availability, no independent holdout'},frames,list(variants),baseline='V509.blend10')

if __name__=='__main__':
    try:run()
    except BaseException as exc:
        OUT.mkdir(exist_ok=True);p=OUT/'run_status.json';p.write_text(json.dumps({'experiment_id':ID,'status':'failed','error':repr(exc)},indent=2)+'\n')
        log=ROOT/'experiments/experiment_log.csv'
        with log.open(newline='') as f:r=csv.DictReader(f);rows=list(r);fields=r.fieldnames
        if not any(row['experiment_id']==ID for row in rows):
            row=dict.fromkeys(fields,'');row.update(experiment_id=ID,hypothesis_id='V5-HIERARCHY',status='failed',baseline_id='V509.blend10',validation_folds='F1-F3',feature_set='nested hierarchical ensemble',model='Poisson ensemble',seed='42',artifact=str(p),notes=repr(exc))
            with log.open('a',newline='') as f:csv.DictWriter(f,fieldnames=fields).writerow(row)
        raise
    finally:subprocess.run([sys.executable,str(ROOT/'scripts/update_metrics_summary.py')],check=True)
