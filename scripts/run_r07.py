"""Fixed-budget feature ablations on the development folds."""
import os, sys, json, time, hashlib, csv, subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1]
os.chdir(root)
sys.path.insert(0,str(root))
for k in ("OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="4"
import pandas as pd
import numpy as np
from src.combined_blocks import blocks, design
from src.availability import attach_fixed_result_availability
from src.canonical_matches import build_canonical_matches
from src.count_metrics import TARGETS,count_metrics
from src.total_share import fit_total_share, share_calibration, corner_inputs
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
    if any(x["experiment_id"]=="R07" for x in rows):
        raise ValueError("Already registered")
    row=dict(experiment_id="R07",hypothesis_id="H10/H19",status="completed" if r["passed"] else "rejected",
        baseline_id="R06.adjusted",data_version="R07 fingerprint",train_cutoff="availability < cutoff",
        validation_folds="F1-F3",feature_set="R06 goals + corner total/share",
        model="poisson_gbdt",hyperparameters="E013 fixed; 3h; variant="+r["winner"],seed=42,
        fit_policy="frozen fold-local",runtime_seconds=r["runtime_seconds"],artifact="experiments/results/R07/run_status.json",
        notes="Best tested vs R06")
    for key in rd.fieldnames[12:22]:
        metric=key.replace("mae_","MAE_").replace("poisson_dev_","deviance_")
        if "total" not in key: metric+="_90"
        row[key]=np.mean([m[r["winner"]][metric]["value"] for m in r["metrics"].values()])
    with path.open("a",newline="") as f:
        csv.DictWriter(f,fieldnames=rd.fieldnames).writerow(row)
    subprocess.run([sys.executable,"scripts/update_metrics_summary.py"],check=True)

def main():
    tick=time.perf_counter()
    cfg=read("configs/r07.json")
    out=Path("experiments/results/R07")
    cache=Path("experiments/results/E021/cache/base.parquet")
    sources=[cache,Path(__file__),*Path("src").glob("*.py"),*[Path("configs/"+k+".json") for k in ("e005","r07","e011_protocol","e015","e016")],Path("data/core_matches.parquet"),Path("data/open_matches.parquet")]
    freq=Path("experiments/results/E019/cache/feed1")
    phase=Path("experiments/results/E020/cache/feed1")
    sources.extend([freq.with_suffix(".npz"),freq.with_suffix(".json"),phase.with_suffix(".json"),
                    Path(str(phase)+"_3.npz"), *Path("experiments/results/R06").glob("F?.parquet"),
                    *Path("experiments/results/E019").glob("feed1_F?_codebook.json")])
    hashes={}
    for p in sources:
        with p.open("rb") as f: hashes[str(p)]=hashlib.file_digest(f,"sha256").hexdigest()
    manifest=read("experiments/results/E028R01/fingerprint.json")
    for p in (str(cache),"data/core_matches.parquet","data/open_matches.parquet"):
        assert hashes[p]==manifest[p]
    out.mkdir(exist_ok=True)
    if (out/"run_status.json").exists(): raise ValueError("Already complete")
    fp=out/"fingerprint.json"
    if fp.exists() and read(fp)!=hashes: raise ValueError("Fingerprint mismatch")
    save(fp,hashes)
    filt=[("kickoff_utc","<",pd.Timestamp("2025-12-01"))]
    core,opened=[pd.read_parquet(f"data/{s}_matches.parquet",filters=filt) for s in ("core","open")]
    d=attach_fixed_result_availability(build_canonical_matches(opened,core),delay_hours=3)
    h=d.set_index("match_id")
    print("Building histories",flush=True)
    from src.alternative_ratings import ratings
    from src.event_inventory import summary_key,lagged_profiles
    from src.event_style import style_history
    from scipy import sparse
    d=d.reset_index(drop=True)
    key=summary_key(Path("data/feed1_events.parquet"),d)
    assert read(freq.with_suffix(".json"))["key"]==key
    assert read(phase.with_suffix(".json"))["key"]==dict(key,transform="e020-v1",spatial=True)
    matrix=sparse.load_npz(freq.with_suffix(".npz"))
    coverage,style=style_history(d,matrix,sparse.load_npz(str(phase)+"_3.npz"))
    print("Event histories ready",flush=True)
    base=pd.read_parquet(cache)
    extra,segments=ratings(d)
    print("Graph and online ratings ready",flush=True)
    groups=blocks(d,base,read("configs/e016.json"),read("configs/e015.json")["variants"]["step08_half180"])
    full=design(groups,"BPSDC")
    full=full.join(list(extra.values()))
    model=read("configs/e011_protocol.json")["model"]
    folds=read("configs/e005.json")["folds"]
    frames=[];metrics={};diagnostics={}
    corners=list(TARGETS[2:])
    for f in folds:
        fid=f["id"]
        start,end=pd.Timestamp(f["start"]),pd.Timestamp(f["end"])
        ids=h.index[h.availability_time<start]
        truth=core.loc[(core.kickoff_utc>=start)&(core.kickoff_utc<end)].set_index("match_id")[list(TARGETS)]
        assert not ids.intersection(truth.index).size
        frame=truth.join(h.loc[truth.index,["kickoff_utc","league_id"]]).join(segments)
        old=pd.read_parquet(f"experiments/results/R06/{fid}.parquet")
        pd.testing.assert_frame_equal(old[list(TARGETS)+["kickoff_utc"]],frame[list(TARGETS)+["kickoff_utc"]])
        preds={"leader":old[["adjusted__"+t for t in TARGETS]].set_axis(TARGETS,axis=1)}
        codes=read(f"experiments/results/E019/feed1_{fid}_codebook.json")["codes"][:20]
        x=full.join(coverage).join(lagged_profiles(d,matrix,codes))
        for n in cfg["variants"]:
            xt,xs=corner_inputs(x,style) if n=="split" else (x,x)
            print(fid,n,len(xt.columns),len(xs.columns),flush=True)
            intensity,allocation=fit_total_share(xt.loc[ids],h.loc[ids,corners],model,
                                                share_x=xs.loc[ids],gbdt_only=True)
            total=intensity.predict(xt.loc[truth.index])
            share=allocation.predict_proba(xs.loc[truth.index])[:,1]
            pred=preds["leader"].copy()
            pred[corners]=np.column_stack([total*share,total*(1-share)])
            preds[n]=pred
        diagnostics[fid]={}
        for n,p in preds.items():
            diff=(p[corners[0]]-p[corners[1]])-(truth[corners[0]]-truth[corners[1]])
            diagnostics[fid][n]=dict(share=share_calibration(truth,p),difference_mae=float(diff.abs().mean()))
        metrics[fid]={}
        for n,p in preds.items():
            metrics[fid][n]=count_metrics(truth,p)
            for t in TARGETS: frame[n+"__"+t]=p[t]
        frame.to_parquet(out/f"{fid}.parquet")
        frames.append(frame)
    boot={};guard={}
    for n in preds:
        if n=="leader":continue
        ref="leader"
        boot[n]=[paired_macro_bootstrap(frames,base=ref,candidate=n,block_days=b) for b in (7,14,28)]
        guard[n]=[(fid,k) for fid,m in metrics.items() for k,v in m[n].items() if v["value"]>1.05*m[ref][k]["value"]]
    n=min(cfg["variants"],key=lambda k:boot[k][0]["score"])
    b=boot[n][0]
    boot["split_vs_common"]=[paired_macro_bootstrap(frames,base="common",candidate="split")]
    report=dict(experiment_id="R07",status="completed",passed=b["score"]<1,winner=n,metrics=metrics,
                diagnostics=diagnostics,bootstrap=boot,guardrails=guard,runtime_seconds=round(time.perf_counter()-tick,3))
    save(out/"run_status.json",report)
    register(report)
    print("R07 completed",n,b)

if __name__=="__main__":main()
