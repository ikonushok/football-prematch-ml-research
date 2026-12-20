"""Compare numerical stability of predefined V407 optimizer steps."""
import json,time
from pathlib import Path
import numpy as np
from run_v402 import ROOT,add_diagnostic
from run_v404_v407 import load,matrix
from src.v3_blend import joint

OUT=ROOT/'experiments/results/V417S2'

def run():
    started=time.perf_counter();OUT.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(42);folds={}
    for fold in (1,2,3):
        inner,outer,y=load(fold);a,b=matrix(inner),matrix(outer)
        noise=[rng.uniform(-eps,eps,size=a.shape) for eps in (1e-10,1e-8,1e-7) for _ in range(3)]
        fold_result={}
        for name,step in [('default',None),('eps1e6',1e-6),('eps1e5',1e-5)]:
            reference,w=joint(y,a,b,finite_difference_step=step);trials=[]
            for idx,n in enumerate(noise):
                p,weights=joint(y,a+n,b,finite_difference_step=step)
                trials.append({'epsilon':(1e-10,1e-8,1e-7)[idx//3],'max_prediction_delta':float(np.max(abs(p-reference))),
                               'max_weight_delta':float(np.max(abs(np.asarray(weights)-w)))})
            fold_result[name]=trials
        folds[f'F{fold}']=fold_result;print('F'+str(fold),{k:max(x['max_prediction_delta'] for x in v) for k,v in fold_result.items()},flush=True)
    elapsed=time.perf_counter()-started
    report={'experiment_id':'V417S2','status':'completed','baseline_id':'V407.full','seed':42,'folds':folds,'runtime_seconds':elapsed,'scope':'post-diagnostic perturbation stability comparison on cached forecasts, no raw replay'}
    p=OUT/'run_status.json';p.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');add_diagnostic('V417S2','V407.full','numerical stability of optimizer steps',elapsed,str(p.relative_to(ROOT)),report['scope'])

if __name__=='__main__':run()
