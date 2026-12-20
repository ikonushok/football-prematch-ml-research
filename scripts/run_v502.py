"""Summarize development-statistic coverage and field availability evidence."""
import csv,json,subprocess,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
from run_v402 import ROOT

ID='V502';OUT=ROOT/'experiments/results'/ID

def run():
    start=time.perf_counter();OUT.mkdir(parents=True,exist_ok=False)
    d=pd.read_parquet(ROOT/'experiments/results/V302/matches.parquet')
    cutoff=pd.Timestamp('2025-12-01')
    if not (pd.to_datetime(d.kickoff_utc)<cutoff).all() or not d.match_id.is_unique:
        raise ValueError('development cutoff or duplicate ID failure')
    stat_fields=sorted(c[:-2] for c in d.columns if c.endswith('_h') and c[:-2]+'_a' in d.columns)
    if not stat_fields:raise ValueError('No paired statistics')
    all_rows=[];field_rows=[]
    months=pd.to_datetime(d.kickoff_utc).dt.strftime('%Y-%m')
    group=pd.DataFrame({'league_id':d.league_id.astype(str),'month':months})
    for field in stat_fields:
        for side in ('h','a'):
            name=field+'_'+side;values=pd.to_numeric(d[name],errors='coerce')
            finite=np.isfinite(values);v=values[finite]
            field_rows.append({'field':field,'side':side,'rows':len(d),'available':int(finite.sum()),'coverage':float(finite.mean()),'negative':int((v<0).sum()),'min':None if v.empty else float(v.min()),'max':None if v.empty else float(v.max()),'published_at_available':False})
            a=group.assign(available=finite.to_numpy()).groupby(['league_id','month'],dropna=False).available.agg(['size','sum']).reset_index()
            a['field']=field;a['side']=side;a['coverage']=a['sum']/a['size'];all_rows.append(a)
    table=pd.concat(all_rows,ignore_index=True);table.to_csv(OUT/'coverage_by_league_month.csv',index=False)
    summary=pd.DataFrame(field_rows);summary.to_csv(OUT/'field_summary.csv',index=False)
    report={'experiment_id':ID,'status':'completed','baseline_id':'V417S1.eps1e5','runtime_seconds':time.perf_counter()-start,'development_matches':len(d),'leagues':int(d.league_id.nunique()),'fields':stat_fields,'field_summary':'field_summary.csv','coverage':'coverage_by_league_month.csv',
            'availability':'publication timestamps and historical provider identity not established. Synthetic availability_time is an assumed delay, not source evidence.',
            'limits':'No data newer than 2025-11-30; coverage and value ranges only. Units, provider changes, publication lags and feature usability require source evidence.'}
    path=OUT/'run_status.json';path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    log=ROOT/'experiments/experiment_log.csv'
    with log.open(newline='') as f:reader=csv.DictReader(f);rows=list(reader);fields=reader.fieldnames
    if any(x['experiment_id']==ID for x in rows):raise ValueError('duplicate experiment')
    row=dict.fromkeys(fields,'');row.update(experiment_id=ID,hypothesis_id='V5-DATA',status='completed',baseline_id='V417S1.eps1e5',data_version='development only, before December 2025',validation_folds='diagnostic',feature_set='coverage by league month field side',model='diagnostic',seed='42',fit_policy='no model fitting',runtime_seconds=str(report['runtime_seconds']),artifact=str(path.relative_to(ROOT)),notes=report['limits'])
    with log.open('a',newline='') as f:csv.DictWriter(f,fieldnames=fields).writerow(row)
    print('matches',len(d),'fields',len(stat_fields),'group_rows',len(table),'seconds',report['runtime_seconds'],flush=True)

if __name__=='__main__':
    try:run()
    finally:subprocess.run([sys.executable,str(ROOT/'scripts/update_metrics_summary.py')],check=True)
