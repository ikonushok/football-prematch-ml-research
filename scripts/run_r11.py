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
from src.quarter_search import inner_ids
from src.loss_blend import forecast
from src.family_benchmark import benchmark
from src.target_ensemble import stack
from src.residual_ensemble import residual_correlations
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
    if any(x["experiment_id"]=="R11" for x in rows):
        raise ValueError("Already registered")
    row=dict(experiment_id="R11",hypothesis_id="H22",status="completed" if r["passed"] else "rejected",
        baseline_id="R10.glm_blend",data_version="R11 fingerprint",train_cutoff="availability < cutoff",
        validation_folds="F1-F3",feature_set="Fixed OOF ensemble",
        model=r["winner"],hyperparameters="previous quarter; 3h; variant="+r["winner"],seed=42,
        fit_policy="frozen fold-local",runtime_seconds=r["runtime_seconds"],artifact="experiments/results/R11/run_status.json",
        notes="Best tested vs R10")
    for key in rd.fieldnames[12:22]:
        metric=key.replace("mae_","MAE_").replace("poisson_dev_","deviance_")
        if "total" not in key: metric+="_90"
        row[key]=np.mean([m[r["winner"]][metric]["value"] for m in r["metrics"].values()])
    with path.open("a",newline="") as f:
        csv.DictWriter(f,fieldnames=rd.fieldnames).writerow(row)
    subprocess.run([sys.executable,"scripts/update_metrics_summary.py"],check=True)

def main():
    tick=time.perf_counter()
    cfg=read("configs/r11.json")
    out=Path("experiments/results/R11")
    cache=Path("experiments/results/E021/cache/base.parquet")
    sources=[cache,Path(__file__),*Path("src").glob("*.py"),*[Path("configs/"+k+".json") for k in ("e005","r11","e011_protocol","e015","e016")],Path("data/core_matches.parquet"),Path("data/open_matches.parquet")]
    freq=Path("experiments/results/E019/cache/feed1")
    phase=Path("experiments/results/E020/cache/feed1")
    sources.extend([freq.with_suffix(".npz"),freq.with_suffix(".json"),phase.with_suffix(".json"),
                    Path(str(phase)+"_3.npz"), *Path("experiments/results/R08").glob("F?.parquet"),
                    *Path("experiments/results/E019").glob("feed1_F?_codebook.json")])
    sources.append(Path("experiments/results/R08/run_status.json"))
    for k in ["R09","R10",*cfg["legacy"]]:
        sources.extend(Path("experiments/results",k).glob("feed1_F?.parquet" if k=="E019" else "F?.parquet"))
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
    previous=None
    weights=read("experiments/results/R08/run_status.json")["selection"]
    for f in folds:
        fid=f["id"]
        start,end=pd.Timestamp(f["start"]),pd.Timestamp(f["end"])
        ids=h.index[h.availability_time<start]
        truth=core.loc[(core.kickoff_utc>=start)&(core.kickoff_utc<end)].set_index("match_id")[list(TARGETS)]
        assert not ids.intersection(truth.index).size
        frame=truth.join(h.loc[truth.index,["kickoff_utc","league_id"]]).join(segments)
        def get(k,name):
            prefix="feed1_" if k=="E019" else ""
            old=pd.read_parquet(f"experiments/results/{k}/{prefix}{fid}.parquet")
            assert old.index.is_unique and set(old.index)==set(truth.index)
            old=old.loc[truth.index]
            pd.testing.assert_frame_equal(old[list(TARGETS)+["kickoff_utc"]],frame[list(TARGETS)+["kickoff_utc"]],check_dtype=False)
            return old[[name+"__"+t for t in TARGETS]].set_axis(TARGETS,axis=1)
        names=["hist","poisson_glm","catboost"]
        test={k:get("R09","rich_"+k) for k in names}
        test["median"]=get("R08","median")
        legacy=sum(get(k,v) for k,v in cfg["legacy"].items())/4
        inner=start-pd.DateOffset(months=3)
        months=inner_ids(h,start)
        idx=months[0].append(months[1:])
        if previous is None:
            counts=support(matrix,np.flatnonzero((d.availability_time<inner).to_numpy()))
            order=np.lexsort((np.arange(len(counts)),-counts))
            book=order[counts[order]>0][:20].tolist()
            assert book==weights[fid]["inner_codes"]
            data=inputs(book)
            labels=h.loc[h.availability_time<inner,list(TARGETS)]
            train={}
            for k in names:
                print("Inner",k,flush=True)
                train[k],_=benchmark(k,data,labels,idx)
            print("Inner median",flush=True)
            train["median"]=forecast(data,h,inner,idx,model,"absolute_error")
            del data
        else:
            assert previous_start==inner and previous_end==start
            train={k:p.loc[idx] for k,p in previous.items()}
        previous,previous_start,previous_end=test,start,end
        preds,audit=stack(h.loc[idx,list(TARGETS)],train,test)
        preds.update(single=get("R10","glm"),leader=get("R10","glm_blend"),legacy=legacy)
        losses={k:(p-truth).abs() for k,p in test.items()}
        selection[fid]=dict(n=len(idx),audit=audit,errors=residual_correlations(truth,test),
             absolute_losses={t:pd.DataFrame({k:p[t] for k,p in losses.items()}).corr().to_dict() for t in TARGETS})
        print(fid,"stack complete",flush=True)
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
    comparison={k:paired_macro_bootstrap(frames,base="weighted",candidate=k) for k in preds if k.startswith("without_")}
    n=min(variants,key=lambda k:boot[k][0]["score"])
    b=boot[n][0]
    report=dict(experiment_id="R11",status="completed",passed=b["score"]<1,winner=n,metrics=metrics,
                selection=selection,cpu_seconds=time.process_time(),ablation=comparison,bootstrap=boot,guardrails=guard,runtime_seconds=round(time.perf_counter()-tick,3))
    save(out/"run_status.json",report)
    register(report)
    print("R11 completed",n,b)

if __name__=="__main__":main()
