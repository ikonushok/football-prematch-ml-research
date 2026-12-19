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
from src.quarter_search import inner_ids,fit_grid,select
from src.loss_blend import mix
from src.event_inventory import support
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
    if any(x["experiment_id"]=="R10" for x in rows):
        raise ValueError("Already registered")
    row=dict(experiment_id="R10",hypothesis_id="H21",status="completed" if r["passed"] else "rejected",
        baseline_id="R08.blend",data_version="R10 fingerprint",train_cutoff="availability < cutoff",
        validation_folds="F1-F3",feature_set="R06 inputs, quarterly search",
        model=r["winner"],hyperparameters="8 per family, 3 seeds; 3h; variant="+r["winner"],seed=42,
        fit_policy="frozen fold-local",runtime_seconds=r["runtime_seconds"],artifact="experiments/results/R10/run_status.json",
        notes="Best tested vs R08")
    for key in rd.fieldnames[12:22]:
        metric=key.replace("mae_","MAE_").replace("poisson_dev_","deviance_")
        if "total" not in key: metric+="_90"
        row[key]=np.mean([m[r["winner"]][metric]["value"] for m in r["metrics"].values()])
    with path.open("a",newline="") as f:
        csv.DictWriter(f,fieldnames=rd.fieldnames).writerow(row)
    subprocess.run([sys.executable,"scripts/update_metrics_summary.py"],check=True)

def main():
    tick=time.perf_counter()
    cfg=read("configs/r10.json")
    out=Path("experiments/results/R10")
    cache=Path("experiments/results/E021/cache/base.parquet")
    sources=[cache,Path(__file__),*Path("src").glob("*.py"),*[Path("configs/"+k+".json") for k in ("e005","r10","e011_protocol","e015","e016")],Path("data/core_matches.parquet"),Path("data/open_matches.parquet")]
    freq=Path("experiments/results/E019/cache/feed1")
    phase=Path("experiments/results/E020/cache/feed1")
    sources.extend([freq.with_suffix(".npz"),freq.with_suffix(".json"),phase.with_suffix(".json"),
                    Path(str(phase)+"_3.npz"), *Path("experiments/results/R08").glob("F?.parquet"),
                    *Path("experiments/results/E019").glob("feed1_F?_codebook.json")])
    sources.append(Path("experiments/results/R08/run_status.json"))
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
    from src.goal_quality import goal_blocks
    quality,adjustment=goal_blocks(d,groups["S"])
    frames=[];metrics={};selection={}
    def inputs(codes):
        x=full.join(coverage).join(lagged_profiles(d,matrix,codes))
        return {"corners":x,"goals":x.join(quality).join(adjustment)}
    variants=cfg["variants"]
    deadline=3600*cfg["cpu_hours"]
    weights=read("experiments/results/R08/run_status.json")["selection"]
    for f in folds:
        fid=f["id"]
        start,end=pd.Timestamp(f["start"]),pd.Timestamp(f["end"])
        ids=h.index[h.availability_time<start]
        truth=core.loc[(core.kickoff_utc>=start)&(core.kickoff_utc<end)].set_index("match_id")[list(TARGETS)]
        assert not ids.intersection(truth.index).size
        frame=truth.join(h.loc[truth.index,["kickoff_utc","league_id"]]).join(segments)
        old=pd.read_parquet(f"experiments/results/R08/{fid}.parquet")
        pd.testing.assert_frame_equal(old[list(TARGETS)+["kickoff_utc"]],frame[list(TARGETS)+["kickoff_utc"]])
        preds={"leader":old[["blend__"+t for t in TARGETS]].set_axis(TARGETS,axis=1)}
        codes=read(f"experiments/results/E019/feed1_{fid}_codebook.json")["codes"][:20]
        preds["poisson"]=old[["leader__"+t for t in TARGETS]].set_axis(TARGETS,axis=1)
        inner=start-pd.DateOffset(months=3)
        months=inner_ids(h,start)
        idx=months[0].append(months[1:])
        counts=support(matrix,np.flatnonzero((d.availability_time<inner).to_numpy()))
        order=np.lexsort((np.arange(len(counts)),-counts))
        book=order[counts[order]>0][:20].tolist()
        assert book==weights[fid]["inner_codes"]
        inner_pred=fit_grid(inputs(book),h,inner,idx,cfg,deadline)
        chosen,scores=select(inner_pred,h[list(TARGETS)],months)
        print(fid,chosen,flush=True)
        item=selection[fid]=dict(chosen=chosen,scores=scores,months=list(map(len,months)),
                                 weights=weights[fid]["weights"],seeds={})
        data=inputs(codes)
        median=old[["median__"+t for t in TARGETS]].set_axis(TARGETS,axis=1)
        for seed in cfg["seeds"]:
            test=fit_grid(data,h,start,truth.index,cfg,deadline,chosen,seed)
            item["seeds"][seed]={}
            for kind,name in chosen.items():
                p=test[name]
                item["seeds"][seed][kind]=count_metrics(truth,p)
                preds[kind]=preds.get(kind,0)+p/len(cfg["seeds"])
        del data
        for kind in chosen:
            preds[kind+"_blend"]=mix(preds[kind],median,item["weights"])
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
    comparison={k:paired_macro_bootstrap(frames,base="poisson",candidate=k,draws=2000) for k in variants}
    n=min(variants,key=lambda k:boot[k][0]["score"])
    b=boot[n][0]
    report=dict(experiment_id="R10",status="completed",passed=b["score"]<1,winner=n,metrics=metrics,
                selection=selection,cpu_seconds=time.process_time(),vs_r06=comparison,bootstrap=boot,guardrails=guard,runtime_seconds=round(time.perf_counter()-tick,3))
    if time.process_time()>deadline: raise TimeoutError("CPU limit")
    save(out/"run_status.json",report)
    register(report)
    print("R10 completed",n,b)

if __name__=="__main__":main()
