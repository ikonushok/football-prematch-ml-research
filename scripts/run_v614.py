"""V614: retro paired bootstrap of nearest historical candidates vs current leader.

Diagnostic only. Compares V517.blend10, V508W.fixed01 and V417S1.eps1e5
against V605.fixed_blend on identical F1-F3 folds and match IDs (verified by
index equality), using the same paired macro bootstrap protocol. Leader
selection is unchanged regardless of outcome: V605.fixed_blend earned the
lead prospectively at launch (score 0.999804 vs incumbent V517.blend10);
any candidate showing score < 1 here must be challenged through a new
prospective experiment, not this retro comparison.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='4'
import csv,json,sys,time,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
import numpy as np
import pandas as pd

from v3_oof import T,results
from run_v404_v407 import prediction
from v3_registry import control
from src.research_diagnostics import paired_macro_bootstrap

ID='V614';OUT=results/ID
CANDIDATES={'v517_blend10':'V517.blend10','v508w_fixed01':'V508W.fixed01','v417s1_eps1e5':'V417S1.eps1e5'}

def main():
    tick=time.perf_counter()
    if OUT.exists() and (OUT/'run_status.json').exists():raise FileExistsError(ID)
    OUT.mkdir(parents=True,exist_ok=True)
    if control()!='V605.fixed_blend':raise ValueError('Frozen control changed: '+str(control()))
    frames=[]
    for i in (1,2,3):
        f=pd.read_parquet(results/'V605'/f'F{i}.parquet')
        ids=f.index
        out=f[list(T)+['kickoff_utc']].copy()
        leader=prediction('V605.fixed_blend',i,ids)
        for j,t in enumerate(T):out[f'leader__{t}']=leader[:,j]
        for name,tag in CANDIDATES.items():
            pred=prediction(tag,i,ids)
            if np.array_equal(pred,leader):raise ValueError('Duplicate leader: '+name)
            for j,t in enumerate(T):out[f'{name}__{t}']=pred[:,j]
        frames.append(out)
    boots={n:[paired_macro_bootstrap(frames,base='leader',candidate=n,block_days=b) for b in (7,14,28)]
           for n in CANDIDATES}
    report={'experiment_id':ID,'status':'completed','config':'configs/v614.json',
            'scope':'diagnostic retro comparison; no leader selection; identical folds and match IDs '
                    '(leader columns from registered V605 frames, candidates from registered F1-F3 parquets)',
            'leader':'V605.fixed_blend','candidates':list(CANDIDATES),
            'bootstrap':boots,
            'note':'scores below 1 are possible for V517.blend10 by symmetry with the V605 launch '
                   'comparison (0.999804); retro scores do not change the leader per launch-incumbent rule',
            'runtime_seconds':time.perf_counter()-tick}
    (OUT/'run_status.json').write_text(json.dumps(report,indent=2,allow_nan=False,default=str)+'\n')
    print(json.dumps({n:round(boots[n][0]['score'],6) for n in CANDIDATES},indent=1))
    log=ROOT/'experiments/experiment_log.csv'
    with log.open(newline='') as f:r=csv.DictReader(f);rows=list(r);fields=r.fieldnames
    if not any(x['experiment_id']==ID for x in rows):
        row=dict.fromkeys(fields,'')
        row.update(experiment_id=ID,hypothesis_id='V6-DIAGNOSTIC',status='completed',
                   baseline_id=control(),validation_folds='diagnostic',
                   feature_set='retro paired bootstrap vs current leader',model='diagnostic',seed='42',
                   fit_policy='no model fitting',runtime_seconds=str(time.perf_counter()-tick),
                   artifact='experiments/results/V614/run_status.json',
                   notes='Retro paired scores of V517/V508W/V417S1 vs V605.fixed_blend; diagnostic, leader unchanged')
        with log.open('a',newline='') as f:csv.DictWriter(f,fieldnames=fields).writerow(row)
    subprocess.run([sys.executable,str(ROOT/'scripts/update_metrics_summary.py')],check=True)

if __name__=='__main__':
    main()
