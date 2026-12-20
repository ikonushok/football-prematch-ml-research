"""Preserve launch control and refresh the leaderboard after each registration."""
import csv,json,sys,subprocess
from pathlib import Path
import numpy as np
from run_r11c import count_metrics,paired_macro_bootstrap,TARGETS

R=Path('experiments/results')
log=Path('experiments/experiment_log.csv')


def control():
    return json.loads((R/'V302'/'leader.json').read_text()) if (R/'V302'/'leader.json').exists() else 'R11C.corrected'


def register(key,label,seconds,extra,frames=None,names=(),status='completed',baseline=None):
    base=baseline or control()
    assert base==control()
    rows=list(csv.DictReader(log.open()))
    assert not any(r['experiment_id']==key for r in rows)
    out=R/key
    out.mkdir(exist_ok=True)
    file=out/'run_status.json'
    row=dict(experiment_id=key,baseline_id=base,hypothesis_id=key,feature_set=label,
             status=status,artifact=str(file),runtime_seconds=seconds,seed=42,model='v3',
             train_cutoff='availability < cutoff',validation_folds='F1-F3' if frames else 'diagnostic',
             data_version='V302',fit_policy='frozen')
    report=dict(extra,experiment_id=key,baseline_id=base,runtime_seconds=seconds,status=status)
    leader=base
    if frames:
        metrics={}
        for i,f in enumerate(frames,1):
            truth=f[list(TARGETS)]
            metrics[str(i)]={n:count_metrics(truth,f[[n+'__'+t for t in TARGETS]].set_axis(TARGETS,axis=1)) for n in ['leader',*names]}
            f.to_parquet(out/f'F{i}.parquet')
        boot={n:[paired_macro_bootstrap(frames,base='leader',candidate=n,block_days=b) for b in (7,14,28)] for n in names}
        winner=min(names,key=lambda n:boot[n][0]['score'])
        report.update(metrics=metrics,bootstrap=boot,winner=winner)
        for col,m in zip(list(rows[0])[12:22],['MAE_'+t for t in TARGETS]+['deviance_'+t for t in TARGETS]+['MAE_total_goals','MAE_total_corners']):
            row[col]=np.mean([f[winner][m]['value'] for f in metrics.values()])
        if status == 'completed' and boot[winner][0]['score']<1:
            leader=key+'.'+winner
        print(key,base,{n:round(100*(1-v[0]['score']),5) for n,v in boot.items()},flush=True)
    file.write_text(json.dumps(report,indent=2,allow_nan=False,default=str)+'\n')
    with log.open('a',newline='') as f:
        csv.DictWriter(f,fieldnames=rows[0].keys()).writerow(row)
    subprocess.run([sys.executable,'scripts/update_metrics_summary.py'],check=True)
    (R/'V302'/'leader.json').write_text(json.dumps(leader))
