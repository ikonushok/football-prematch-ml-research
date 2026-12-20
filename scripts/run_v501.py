"""Audit current leaders, frozen prediction evidence and ranking."""
import csv,json,subprocess,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
from run_v402 import ROOT,load_rows,transitions,independent_ranking,rendered_ids,synthetic_checks

ID='V501'
OUT=ROOT/'experiments/results'/ID
T=['home_goals_90','away_goals_90','home_corners_90','away_corners_90']
MODELS={'V417S1':'eps1e5','V407':'full','V417FIX':'analytic','V321':'joint','R11C':'corrected'}


def run():
    start=time.perf_counter();OUT.mkdir(parents=True,exist_ok=False)
    rows=load_rows();leader,variant,history,paired=transitions(rows)
    if f'{leader["experiment_id"]}.{variant}'!='V417S1.eps1e5':raise ValueError('leader mismatch')
    if json.loads((ROOT/'experiments/results/V302/leader.json').read_text())!='V417S1.eps1e5':raise ValueError('leader file mismatch')
    ranking=independent_ranking(rows,leader);rendered=rendered_ids()
    if [n for n,_ in ranking]!=rendered:raise ValueError('independent ranking differs from rendered table')
    synthetic=synthetic_checks();folds={};replay_pass=True
    for fold in (1,2,3):
        forecasts={}
        for model,tag in MODELS.items():
            df=pd.read_parquet(ROOT/f'experiments/results/{model}/F{fold}.parquet')
            if not df.index.is_unique:raise ValueError(f'{model} duplicate IDs')
            forecasts[model]=df
        lead=forecasts['V417S1'];idx=lead.index
        for name,df in forecasts.items():
            if not df.index.equals(idx):raise ValueError(f'{name} ID order mismatch')
            np.testing.assert_allclose(df[T].to_numpy(),lead[T].to_numpy(),equal_nan=True)
            pred=df[[MODELS[name]+'__'+t for t in T]].to_numpy()
            if not np.isfinite(pred).all() or (pred<0).any():raise ValueError('invalid forecast')
        raw=[]
        for n in ('V417RAW3','V417RAW4'):
            r=pd.read_parquet(ROOT/f'experiments/results/{n}/F{fold}.parquet')
            if not r.index.equals(idx):raise ValueError(f'{n} ID mismatch')
            delta=float(np.abs(r.to_numpy()-lead[['eps1e5__'+t for t in T]].to_numpy()).max())
            raw.append(delta)
        pass_fold=max(raw)<=1e-8;replay_pass &= pass_fold
        folds[f'F{fold}']={'rows':len(idx),'models':list(MODELS),'raw_max_abs_delta':raw,'within_tolerance':pass_fold,
                          'valid_targets':[int(lead[t].notna().sum()) for t in T]}
    status='completed' if replay_pass else 'failed'
    report={'experiment_id':ID,'status':status,'baseline_id':'V417S1.eps1e5','folds':folds,
            'synthetic':synthetic,'ranking_matches':True,'leader_transitions':history,
            'runtime_seconds':time.perf_counter()-start,'reason':None if replay_pass else 'raw rebuild differs from stored leader beyond 1e-8',
            'limitations':'No independent holdout; source availability not confirmed'}
    artifact=OUT/'run_status.json';artifact.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    log=ROOT/'experiments/experiment_log.csv'
    with log.open(newline='') as f:reader=csv.DictReader(f);existing=list(reader);fields=reader.fieldnames
    if any(x['experiment_id']==ID for x in existing):raise ValueError('duplicate experiment ID')
    row=dict.fromkeys(fields,'');row.update(experiment_id=ID,hypothesis_id='V5-AUDIT',status=status,baseline_id='V417S1.eps1e5',data_version='development F1-F3; spring excluded',validation_folds='F1-F3',feature_set='leader and ranking audit',model='diagnostic',seed='42',fit_policy='no fitting',runtime_seconds=str(report['runtime_seconds']),artifact=str(artifact.relative_to(ROOT)),notes=report['reason'] or 'audit completed')
    with log.open('a',newline='') as f:csv.DictWriter(f,fieldnames=fields).writerow(row)
    print(status,folds,flush=True)

if __name__=='__main__':
    try:run()
    finally:subprocess.run([sys.executable,str(ROOT/'scripts/update_metrics_summary.py')],check=True)
