"""Train-only event count dictionary with forward validation."""
import sys, json, time, csv, subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
import numpy as np
import pandas as pd
from scipy import sparse
from src.canonical_matches import build_canonical_matches
from src.availability import attach_fixed_result_availability
from src.event_inventory import summary_key, file_hash
from src.event_mapping import discover, counts, quality, passes


def read(path):
    return json.loads((root/path).read_text())


def assess(d,m,rows,cols,rule):
    y=d.iloc[rows][cols].to_numpy(dtype=float)
    p=counts(m[rows],rule)
    q=quality(y,p)
    q["leagues"]={}
    for league,ix in d.iloc[rows].groupby("league_id").indices.items():
        if len(ix)>=30:
            q["leagues"][str(league)]=quality(y[ix],p[ix])
    q["examples"]=[dict(id=int(d.match_id.iloc[rows[i]]),observed=y[i].tolist(),counts=p[i].tolist())
                   for i in np.flatnonzero((y!=p).any(axis=1))[:5]]
    return q


def main():
    tick=time.perf_counter()
    cfg=read("configs/r03.json")
    out=root/"experiments/results/R03"
    registry=root/"experiments/experiment_log.csv"
    with registry.open(newline="") as f:
        reader=csv.DictReader(f)
        if any(r["experiment_id"]=="R03" for r in reader) or out.exists():
            raise ValueError("R03 already exists")
    filters=[("kickoff_utc","<",pd.Timestamp("2025-12-01"))]
    core,opened=[pd.read_parquet(root/f"data/{name}_matches.parquet",filters=filters) for name in ("core","open")]
    d=attach_fixed_result_availability(build_canonical_matches(opened,core),delay_hours=cfg["delay"]).reset_index(drop=True)
    report={}
    for feed in ("feed1","feed2","feed3"):
        cache=root/"experiments/results/E019/cache"/feed
        info=read(cache.with_suffix(".json"))
        assert summary_key(root/f"data/{feed}_events.parquet",d)==info["key"]
        path=cache.with_suffix(".npz")
        m=sparse.load_npz(path)
        assert m.shape==(len(d),3072) and m.sum()==info["audit"]["retained"]
        covered=np.asarray(m.sum(axis=1)).ravel()>0
        report[feed]=dict(manifest=info,cache_sha256=file_hash(path),folds={})
        evaluate_feed(d,m,feed,cfg,report,covered)
    runtime=round(time.perf_counter()-tick,3)
    out.mkdir()
    (out/"run_status.json").write_text(json.dumps(dict(experiment_id="R03",status="completed",
        runtime_seconds=runtime,feeds=report,protocol=cfg),indent=2,allow_nan=False)+"\n")
    with registry.open("a",newline="") as f:
        csv.DictWriter(f,fieldnames=reader.fieldnames).writerow(dict(experiment_id="R03",hypothesis_id="H07",
          status="completed",model="count mapping",feature_set="Feed1–3 count dictionary, diagnostic only",
          train_cutoff="before last inner month",validation_folds="F1-F3",runtime_seconds=runtime,
          artifact="experiments/results/R03/run_status.json",notes="No predictive metrics. Synthetic 3h availability."))
    subprocess.run([sys.executable,str(root/"scripts/update_metrics_summary.py")],check=True)


def evaluate_feed(d,m,feed,cfg,report,covered):
    for fold in read(cfg["folds"])["folds"]:
        start,end=pd.Timestamp(fold["start"]),pd.Timestamp(fold["end"])
        cut=start-pd.DateOffset(months=1)
        masks={"train":d.availability_time<cut,
               "validation":(d.kickoff_utc>=cut)&(d.availability_time<start),
               "outer":(d.kickoff_utc>=start)&(d.kickoff_utc<end)&d.is_core_match}
        results={}
        report[feed]["folds"][fold["id"]]=results
        for target,cols in cfg["targets"].items():
            y=d[cols].to_numpy(dtype=float)
            valid=(np.isfinite(y)&(y>=0)&(y==np.floor(y))).all(axis=1)
            rows={k:np.flatnonzero(mask&covered&valid) for k,mask in masks.items()}
            r=results[target]={"eligible":{k:int((mask&valid).sum()) for k,mask in masks.items()},
               "covered":{k:len(ix) for k,ix in rows.items()},"status":"insufficient_history"}
            tr=rows["train"]
            if len(tr)<cfg["min_pairs"]: continue
            candidates=discover(m[tr],y[tr],cfg["max_terms"])
            if not candidates:
                r["status"]="neutral"
                continue
            rule=candidates[0]
            r["ranking"]=candidates
            for k in ("train","validation"):
                r[k]=assess(d,m,rows[k],cols,rule)
            r["status"]="count_proxy" if all(passes(r[k],cfg) for k in ("train","validation")) else "neutral"
            r["outer"]=assess(d,m,rows["outer"],cols,rule)
            print(feed,fold["id"],target,rule["codes"],rule["reversed"],r["status"],
                  [round(r[k].get("exact",0),4) for k in masks],flush=True)


if __name__=="__main__": main()
