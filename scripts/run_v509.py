"""Empirical-Bayes structural Poisson against fixed shrinkage and leader."""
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
from v3_oof import T,results
from v3_registry import register,control
from run_v404_v407 import frame,prediction

ID='V509';OUT=results/ID

def run():
    start=time.perf_counter()
    if OUT.exists():raise FileExistsError(OUT)
    if control()!='V417S1.eps1e5':raise ValueError('Frozen control changed')
    d=pd.read_parquet(results/'V302/matches.parquet')
    if not d.match_id.is_unique or not (d.kickoff_utc<pd.Timestamp('2025-12-01')).all():raise ValueError('Invalid data membership')
    h=d.set_index('match_id');starts=pd.date_range('2025-03-01',periods=3,freq='3MS');frames=[];audit={}
    for i,cutoff in enumerate(starts,1):
        train=d.loc[d.availability_time<cutoff].copy();test=d.loc[d.is_core_match & (d.kickoff_utc>=cutoff) & (d.kickoff_utc<cutoff+pd.DateOffset(months=3))].copy()
        if set(train.match_id)&set(test.match_id) or not (train.availability_time<cutoff).all():raise ValueError('Temporal overlap')
        ids=pd.Index(test.match_id,name='match_id');leader=prediction('V417S1.eps1e5',i,ids)
        variants={};meta={};families={}
        for family in ('goals','corners'):
            penalties,detail=estimate_block_ridges(train,family)
            print('F'+str(i),family,'ridge',penalties,flush=True)
            fixed=StructuralPoisson(ridge=20,max_iter=400).fit(train,family=family)
            adaptive=StructuralPoisson(ridge=20,max_iter=400,block_ridges=penalties).fit(train,family=family)
            families[family]=(fixed,adaptive);meta[family]={'block_ridges':penalties,'estimation':detail,'fixed_fit':fixed.diagnostics_,'adaptive_fit':adaptive.diagnostics_}
        fixed=predict_structural_counts([families['goals'][0],families['corners'][0]],test).loc[ids,T]
        eb=predict_structural_counts([families['goals'][1],families['corners'][1]],test).loc[ids,T]
        mix=pd.DataFrame(.9*leader+.1*eb.to_numpy(),index=ids,columns=T)
        variants={'fixed20':fixed,'empirical_bayes':eb,'blend10':mix};frames.append(frame(i,variants))
        seen=set(np.r_[train.home_team_id,train.away_team_id]);cold=(~test.home_team_id.isin(seen)|~test.away_team_id.isin(seen)).sum()
        audit[str(i)]={'train_rows':len(train),'rows':len(test),'cutoff':str(cutoff),'cold_team_rows':int(cold),'families':meta}
    register(ID,'Empirical Bayes team, opponent, league and season shrinkage',time.perf_counter()-start,{'folds':audit,'config':'configs/v509.json','limits':'point-in-time team transitions, 3h synthetic release, no independent holdout'},frames,list(variants),baseline='V417S1.eps1e5')

if __name__=='__main__':
    try:run()
    except BaseException as exc:
        OUT.mkdir(exist_ok=True);p=OUT/'run_status.json';p.write_text(json.dumps({'experiment_id':ID,'status':'failed','error':repr(exc)},indent=2)+'\n')
        log=ROOT/'experiments/experiment_log.csv'
        with log.open(newline='') as f:r=csv.DictReader(f);rows=list(r);fields=r.fieldnames
        if not any(row['experiment_id']==ID for row in rows):
            row=dict.fromkeys(fields,'');row.update(experiment_id=ID,hypothesis_id='V5-HIERARCHY',status='failed',baseline_id='V417S1.eps1e5',validation_folds='F1-F3',feature_set='empirical Bayes structural Poisson',model='Poisson',seed='42',artifact=str(p),notes=repr(exc))
            with log.open('a',newline='') as f:csv.DictWriter(f,fieldnames=fields).writerow(row)
        raise
    finally:subprocess.run([sys.executable,str(ROOT/'scripts/update_metrics_summary.py')],check=True)
