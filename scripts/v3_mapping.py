from v3_components import *
from run_r03 import evaluate_feed

if __name__=='__main__':
    tick=time.perf_counter()
    d=pd.read_parquet(cache/'matches.parquet')
    report={}
    out=results/'V303'
    out.mkdir(exist_ok=True)
    for feed in ('feed1','feed2','feed3'):
        m=sparse.load_npz(cache/(feed+'.npz'))
        report[feed]=dict(folds={})
        evaluate_feed(d,m,feed,read_config(root,'r03'),report,m.sum(axis=1).A1>0)
    (out/'mapping.json').write_text(json.dumps(dict(feeds=report,seconds=time.perf_counter()-tick),indent=2))
