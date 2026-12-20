"""Diagnose sensitivity of V407 simplex weights to tiny input changes."""
import json
import time
from pathlib import Path
import numpy as np
from run_v402 import ROOT, add_diagnostic
from run_v404_v407 import load, matrix
from src.v3_blend import joint

OUT = ROOT / 'experiments/results/V417N1'

def run():
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(42)
    folds = {}
    for f in (1,2,3):
        inner,outer,y=load(f)
        a,b=matrix(inner),matrix(outer)
        original, weights = joint(y,a,b)
        rows=[]
        for eps in (1e-10,1e-8,1e-7):
            for repeat in range(3):
                perturb = rng.uniform(-eps,eps,size=a.shape)
                out,w=joint(y,a+perturb,b)
                rows.append({'eps':eps,'repeat':repeat,'max_input_change':float(np.max(abs(perturb))),
                             'max_weight_change':float(np.max(abs(np.asarray(w)-np.asarray(weights)))),
                             'max_prediction_change':float(np.max(abs(out-original)))})
        folds['F'+str(f)] = rows
        print('F'+str(f),rows,flush=True)
    seconds=time.perf_counter()-started
    report={'experiment_id':'V417N1','status':'completed','baseline_id':'V407.full',
            'scope':'Post-observation numerical sensitivity diagnostic on saved inner forecasts, no raw replay or promotion',
            'folds':folds,'runtime_seconds':seconds,'seed':42}
    path=OUT/'run_status.json';path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    add_diagnostic('V417N1','V407.full','meta weight sensitivity',seconds,str(path.relative_to(ROOT)),report['scope'])

if __name__=='__main__':
    run()
