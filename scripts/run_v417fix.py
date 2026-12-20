"""Train and independently reproduce the analytically differentiated stack."""
import csv
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

from run_v402 import ROOT

ID = 'V417FIX'
OUT = ROOT / 'experiments/results' / ID


def child(name):
    import run_v417_raw3_replay as raw
    started=time.perf_counter()
    report=raw.run(experiment_id=name, analytic_jac=True, compare_reference=False)
    report['scope']='Raw development replay of analytic-gradient candidate; historical reference used only in checks'
    report['peak_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
    report['process_seconds']=time.perf_counter()-started
    (ROOT/'experiments/results'/name/'run_status.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


def run():
    import numpy as np
    import pandas as pd
    from run_v404_v407 import frame
    from v3_registry import register,control
    from v3_oof import T
    if control()!='V417S1.eps1e5':
        raise ValueError('Frozen control changed')
    if OUT.exists():raise FileExistsError(OUT)
    started=time.perf_counter()
    for suffix in ('A','B'):
        subprocess.run([sys.executable,__file__,'child',ID+suffix],check=True)
    frames=[]
    for i in (1,2,3):
        a=pd.read_parquet(ROOT/f'experiments/results/{ID}A/F{i}.parquet')
        b=pd.read_parquet(ROOT/f'experiments/results/{ID}B/F{i}.parquet')
        if not a.index.equals(b.index) or not a.index.is_unique:raise ValueError('ID mismatch')
        if not np.isfinite(a.to_numpy()).all() or (a.to_numpy()<0).any():raise ValueError('Invalid prediction')
        np.testing.assert_allclose(a.to_numpy(),b.to_numpy(),atol=1e-8,rtol=0)
        frames.append(frame(i,{'analytic':a[T]}))
    reports=[json.loads((ROOT/'experiments/results'/f'{ID}{s}'/'run_status.json').read_text()) for s in ('A','B')]
    register(ID,'Analytic-gradient stack; independently rebuilt twice from raw development data',time.perf_counter()-started,
             {'children':[ID+'A',ID+'B'],'peak_rss_bytes':[r['peak_rss_bytes'] for r in reports],
              'config':'configs/v417fix.json','scope':'full F1-F3 rerun; historical reference files used for validation; no independent holdout'},
             frames,['analytic'],baseline='V417S1.eps1e5')


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='child':
        child(sys.argv[2])
    else:
        try:run()
        except BaseException as exc:
            if not OUT.exists():OUT.mkdir(parents=True)
            artifact=OUT/'run_status.json';artifact.write_text(json.dumps({'experiment_id':ID,'status':'failed','error':repr(exc)},indent=2)+'\n')
            log=ROOT/'experiments/experiment_log.csv'
            with log.open(newline='') as f:
                reader=csv.DictReader(f);rows=list(reader);fields=reader.fieldnames
            if not any(row['experiment_id']==ID for row in rows):
                row=dict.fromkeys(fields,'');row.update(experiment_id=ID,hypothesis_id='V4-AUDIT',status='failed',baseline_id='V417S1.eps1e5',validation_folds='F1-F3',feature_set='Analytic-gradient stack raw replay',model='diagnostic',seed='42',artifact=str(artifact.relative_to(ROOT)),notes=repr(exc))
                with log.open('a',newline='') as f:csv.DictWriter(f,fieldnames=fields).writerow(row)
            raise
        finally:
            subprocess.run([sys.executable,str(ROOT/'scripts/update_metrics_summary.py')],check=True)
