"""V605: return of V520 branches under the current leader V517.blend10.

Same nested stacking procedure as V520 (V403 inner/outer, V408R1.activity,
V409R1.without_league branch predictions, meta weights fitted on the
preceding chronological month). Three comparisons per roadmap v6 §15:
candidate vs leader (V517.blend10), candidate vs own base (V417S1.eps1e5),
leader+component (leader_blend10) vs leader.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='4'
import csv,json,sys,time,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
import numpy as np
import pandas as pd
from v3_oof import T,h,results,stack_arrays
from src.v3_blend import joint
from run_v404_v407 import frame,matrix,prediction
from v3_registry import register,control
from run_r11c import paired_macro_bootstrap

ID='V605';OUT=results/ID;FAMILIES=('hist','poisson_glm','median')
NAMES=('opponent_stack','joint_stack','fixed_blend','leader_blend10')

def inner_branch(fold, ids, experiment, variant):
    previous=pd.read_parquet(results/experiment/'components'/variant/f'F{fold-1}.parquet')
    if not previous.index.is_unique or not ids.isin(previous.index).all():raise ValueError('Branch IDs missing')
    first=h.loc[ids,'kickoff_utc'].min()
    train=previous.index[(h.loc[previous.index,'availability_time'] < first).to_numpy()]
    if len(train)<100 or len(train.intersection(ids)):raise ValueError('Invalid branch inner training')
    a=np.stack([previous.loc[train,[family+'__'+t for t in T]].to_numpy(float) for family in FAMILIES],axis=2)
    b=np.stack([previous.loc[ids,[family+'__'+t for t in T]].to_numpy(float) for family in FAMILIES],axis=2)
    return stack_arrays(a,b,h.loc[train,T].to_numpy(float)),len(train)

def run():
    started=time.perf_counter()
    if OUT.exists():raise FileExistsError(OUT)
    if control()!='V517.blend10':raise ValueError('Frozen control changed')
    frames=[];audit={}
    for i in (1,2,3):
        inner=pd.read_parquet(results/'V403'/f'inner_F{i}.parquet');outer=pd.read_parquet(results/'V403'/f'outer_F{i}.parquet')
        if not inner.index.is_unique or not outer.index.is_unique or len(inner.index.intersection(outer.index)):raise ValueError('Invalid inner/outer IDs')
        if h.loc[inner.index,'availability_time'].max() >= h.loc[outer.index,'kickoff_utc'].min():raise ValueError('Unreleased inner targets')
        y=h.loc[inner.index,T].to_numpy(float);a,b=matrix(inner),matrix(outer)
        candidates=[];candidate_inner=[];details={}
        for exp,variant in (('V408R1','activity'),('V409R1','without_league')):
            ip,n=inner_branch(i,inner.index,exp,variant)
            df=pd.read_parquet(results/exp/f'F{i}.parquet')
            if not df.index.equals(outer.index):raise ValueError('Outer IDs mismatch')
            op=df[[variant+'__'+t for t in T]].to_numpy(float)
            candidate_inner.append(ip);candidates.append(op);details[exp]={'inner_train':n}
        five_in=np.concatenate([a,candidate_inner[1][:,:,None]],axis=2)
        five_out=np.concatenate([b,candidates[1][:,:,None]],axis=2)
        six_in=np.concatenate([a,*[v[:,:,None] for v in candidate_inner]],axis=2)
        six_out=np.concatenate([b,*[v[:,:,None] for v in candidates]],axis=2)
        five,w5=joint(y,five_in,five_out,finite_difference_step=1e-5)
        six,w6=joint(y,six_in,six_out,finite_difference_step=1e-5)
        old=prediction('V417S1.eps1e5',i,outer.index)
        leader=prediction('V517.blend10',i,outer.index)
        equal=.8*leader+.1*candidates[0]+.1*candidates[1]
        leader_blend=.9*leader+.1*six
        variants={'opponent_stack':pd.DataFrame(five,index=outer.index,columns=T),
                  'joint_stack':pd.DataFrame(six,index=outer.index,columns=T),
                  'fixed_blend':pd.DataFrame(equal,index=outer.index,columns=T),
                  'leader_blend10':pd.DataFrame(leader_blend,index=outer.index,columns=T),
                  'base_v417s1':pd.DataFrame(old,index=outer.index,columns=T)}
        frames.append(frame(i,variants));audit[str(i)]={'inner_rows':len(inner),'branch_inputs':details,'weights5':w5,'weights6':w6}
    register(ID,'Return of V520 activity/opponent branch stacking under leader V517.blend10',time.perf_counter()-started,
             {'folds':audit,'config':'configs/v520.json and configs/v605.json','scope':'chronological nested branch stacking; no independent holdout'},
             frames,list(NAMES),baseline='V517.blend10')
    saved=[pd.read_parquet(OUT/f'F{i}.parquet') for i in (1,2,3)]
    report=json.loads((OUT/'run_status.json').read_text())
    report['vs_own_base']={n:[paired_macro_bootstrap(saved,base='base_v417s1',candidate=n,block_days=b) for b in (7,14,28)] for n in ('opponent_stack','joint_stack','fixed_blend')}
    (OUT/'run_status.json').write_text(json.dumps(report,indent=2,allow_nan=False,default=str)+'\n')

if __name__=='__main__':
    try:run()
    except BaseException as exc:
        OUT.mkdir(exist_ok=True);p=OUT/'run_status.json';p.write_text(json.dumps({'experiment_id':ID,'status':'failed','error':repr(exc)},indent=2)+'\n')
        log=ROOT/'experiments/experiment_log.csv'
        with log.open(newline='') as f:r=csv.DictReader(f);rows=list(r);fields=r.fieldnames
        if not any(row['experiment_id']==ID for row in rows):
            row=dict.fromkeys(fields,'');row.update(experiment_id=ID,hypothesis_id='V6-INTEGRATION',status='failed',baseline_id='V517.blend10',validation_folds='F1-F3',feature_set='return of V520 branches under V517',model='nested stacking',seed='42',artifact=str(p),notes=repr(exc))
            with log.open('a',newline='') as f:csv.DictWriter(f,fieldnames=fields).writerow(row)
        raise
    finally:subprocess.run([sys.executable,str(ROOT/'scripts/update_metrics_summary.py')],check=True)
