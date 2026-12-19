"""Post-hoc simplification of R11 using stored predictions only."""
import csv, json, subprocess, sys, time, os, hashlib
from pathlib import Path
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[1]
os.chdir(root)
sys.path.insert(0,str(root))
from src.research_diagnostics import paired_macro_bootstrap

def read(p):
    return json.loads(Path(p).read_text())

def save(p,obj):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    tmp.replace(p)

def register(r):
    path=Path("experiments/experiment_log.csv")
    with path.open(newline="") as f:
        rd=csv.DictReader(f)
        rows=list(rd)
    if any(x["experiment_id"]=="R11B" for x in rows):
        raise ValueError("Already registered")
    row=dict(experiment_id="R11B",hypothesis_id="H22",status="completed" if r["passed"] else "rejected",
        baseline_id="R11.weighted",data_version="R11 fingerprint",train_cutoff="availability < cutoff",
        validation_folds="F1-F3",feature_set="R11 without CatBoost (post hoc)",
        model=r["winner"],hyperparameters="previous quarter; 3h; variant="+r["winner"],seed=42,
        fit_policy="frozen fold-local",runtime_seconds=r["runtime_seconds"],artifact="experiments/results/R11B/run_status.json",
        notes="Post hoc ablation, same R11 predictions; no retraining")
    for key in rd.fieldnames[12:22]:
        metric=key.replace("mae_","MAE_").replace("poisson_dev_","deviance_")
        if "total" not in key: metric+="_90"
        row[key]=np.mean([m[r["winner"]][metric]["value"] for m in r["metrics"].values()])
    with path.open("a",newline="") as f:
        csv.DictWriter(f,fieldnames=rd.fieldnames).writerow(row)
    subprocess.run([sys.executable,"scripts/update_metrics_summary.py"],check=True)


def main():
    tick=time.perf_counter()
    source=Path("experiments/results/R11")
    out=source.parent/"R11B"
    if (out/"run_status.json").exists():
        raise ValueError("Already complete")
    r=read(source/"run_status.json")
    name="without_catboost"
    paths=[source/f"F{i}.parquet" for i in (1,2,3)]
    frames=[pd.read_parquet(p) for p in paths]
    tests=[paired_macro_bootstrap(frames,base="weighted",candidate=name,block_days=d) for d in (7,14,28)]
    assert tests[0]==r["ablation"][name]
    report=dict(experiment_id="R11B",status="completed",source=str(source),post_hoc=True,
        winner=name,passed=tests[0]["score"]<1,bootstrap={name:tests},
        metrics={fid:{k:m[k] for k in ("weighted",name)} for fid,m in r["metrics"].items()},
        sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths+[source/"run_status.json",Path(__file__)]},
        runtime_seconds=round(time.perf_counter()-tick,3))
    out.mkdir(exist_ok=True)
    save(out/"run_status.json",report)
    register(report)
    print(tests[0])

if __name__=="__main__":
    main()
