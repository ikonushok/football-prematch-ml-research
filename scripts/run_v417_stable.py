"""Compare fixed numerical-difference steps for the V407 stacking problem."""
import json
import time
import numpy as np
import pandas as pd
from run_v404_v407 import load,matrix,frame
from v3_oof import T,results
from v3_registry import register,control
from src.v3_blend import joint


def run():
    tick=time.perf_counter()
    if control()!='V407.full':
        raise ValueError('Frozen control changed')
    frames=[]
    weights={}
    for fold in (1,2,3):
        inner,outer,y=load(fold)
        variants={}
        weights[str(fold)]={}
        for name,eps in [('eps1e6',1e-6),('eps1e5',1e-5)]:
            p,w=joint(y,matrix(inner),matrix(outer),finite_difference_step=eps)
            variants[name]=pd.DataFrame(p,index=outer.index,columns=T)
            weights[str(fold)][name]=w
        frames.append(frame(fold,variants))
    register('V417S1','V407 stacking finite-difference step sensitivity',time.perf_counter()-tick,
             {'weights':weights,'config':'configs/v417s1.json','scope':'post-diagnostic exploratory comparator on cached forecasts'},
             frames,['eps1e6','eps1e5'],status='partial',baseline='V407.full')

if __name__=='__main__':
    run()
