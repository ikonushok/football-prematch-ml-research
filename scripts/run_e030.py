"""Run the locked pipeline on F3 in a fresh process before notebook packaging."""
import sys, os, json, time, resource, hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]
os.chdir(root)
sys.path.insert(0,str(root))
out=root/"experiments/results/E030"
out.mkdir(exist_ok=True)
def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
def run(label):
    tick=time.perf_counter()
    dest=out/(label+".parquet")
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[key]="4"
    from threadpoolctl import threadpool_limits
    from src.final_solution import solve,write_predictions
    with threadpool_limits(limits=4):
        predictions,ids=solve(root,replay=True)
    write_predictions(predictions,ids,dest)
    import pandas as pd
    import numpy as np
    from src.count_metrics import TARGETS
    p=pd.read_parquet(dest).set_index("match_id")
    reference=pd.read_parquet(root/"experiments/results/R11C/F3.parquet")
    assert reference.index.is_unique and set(p.index)==set(reference.index)
    delta=max(float((p.loc[reference.index,t[:-3]]-reference["corrected__"+t]).abs().max()) for t in TARGETS)
    r=dict(seconds=time.perf_counter()-tick,rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024),
           rows=len(p),max_delta=delta,sha256=digest(dest))
    print(r,flush=True)
    assert delta<1e-8 and r["seconds"]<21600 and r["rss_bytes"]<64000000000
    (out/(label+".json")).write_text(json.dumps(r,indent=2)+"\n")
if __name__=="__main__":
    run(sys.argv[1])
