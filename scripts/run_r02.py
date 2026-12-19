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
from src.poisson_gbdt import fit_poisson_gbdt_models,predict_poisson_gbdt_models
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
    if any(x["experiment_id"]=="R02" for x in rows):
        raise ValueError("Already registered")
    row=dict(experiment_id="R02",hypothesis_id="H14_H15",status="completed" if r["passed"] else "rejected",
        baseline_id="E016R1.all / E013",data_version="R02 fingerprint",train_cutoff="availability < cutoff",
        validation_folds="F1-F3",feature_set="E013 + coverage + stats + dynamic + context (BPSDC)",
        model="poisson_gbdt",hyperparameters="E013 fixed; 3h; stats sensitivity 24h",seed=42,
        fit_policy="frozen fold-local",runtime_seconds=r["runtime_seconds"],artifact="experiments/results/R02/run_status.json",
        notes="Primary vs BPS and B; exploratory ablations")
    for key in rd.fieldnames[12:22]:
        metric=key.replace("mae_","MAE_").replace("poisson_dev_","deviance_")
        if "total" not in key: metric+="_90"
        row[key]=np.mean([m["BPSDC"][metric]["value"] for m in r["metrics"].values()])
    with path.open("a",newline="") as f:
        csv.DictWriter(f,fieldnames=rd.fieldnames).writerow(row)
    subprocess.run([sys.executable,"scripts/update_metrics_summary.py"],check=True)

def main():
    tick=time.perf_counter()
    cfg=read("configs/r02.json")
    out=Path("experiments/results/R02")
    cache=Path("experiments/results/E021/cache/base.parquet")
    sources=[cache,Path(__file__),*Path("src").glob("*.py"),*[Path("configs/"+k+".json") for k in ("e005","r02","e011_protocol","e015","e016")],Path("data/core_matches.parquet"),Path("data/open_matches.parquet")]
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
    groups=blocks(d,pd.read_parquet(cache),read("configs/e016.json"),read("configs/e015.json")["variants"]["step08_half180"])
    model=read(cfg["model"])["model"]
    frames=[]; metrics={}; checks={}
    for fold in read(cfg["folds"])["folds"]:
        fid=fold["id"]
        start,end=pd.Timestamp(fold["start"]),pd.Timestamp(fold["end"])
        ids=h.index[h.availability_time<start]
        truth=core.loc[(core.kickoff_utc>=start)&(core.kickoff_utc<end)].set_index("match_id")[list(TARGETS)]
        assert not ids.intersection(truth.index).size
        frame=truth.join(h.loc[truth.index,["kickoff_utc","league_id"]])
        preds={};checks[fid]={}
        for name in cfg["variants"]+cfg["sensitivity"]:
            cp=out/f"{fid}_{name}.parquet"
            if cp.exists():
                preds[name]=pd.read_parquet(cp)
                continue
            x=design(groups,name)
            print(fid,name,len(x.columns),flush=True)
            models,cols=fit_poisson_gbdt_models(x.loc[ids].reset_index(),h.loc[ids,list(TARGETS)],feature_columns=list(x),**model)
            pred=predict_poisson_gbdt_models(models,x.loc[truth.index].reset_index(),feature_columns=cols).loc[truth.index]
            preds[name]=pred
            tmp=cp.with_suffix(".tmp")
            pred.to_parquet(tmp);tmp.replace(cp)
            del models,x
        for n,e,prefix in [("B","E013","elo_margin"),("BP","E016R1","coverage"),("BPS","E016R1","all"),("BD","E015R1","step08_half180"),("BC","E017B","strength")]:
            old=pd.read_parquet(f"experiments/results/{e}/{fid}.parquet").loc[truth.index]
            pd.testing.assert_frame_equal(old[list(TARGETS)],truth,check_dtype=False)
            checks[fid][n]=max(float((preds[n][t]-old[prefix+"__"+t]).abs().max()) for t in TARGETS)
        preds["mean"]=(preds["BPS"]+preds["BD"]+preds["BC"])/3
        metrics[fid]={}
        for n,p in preds.items():
            metrics[fid][n]=count_metrics(truth,p)
            for t in TARGETS: frame[n+"__"+t]=p[t]
        frame.to_parquet(out/f"{fid}.parquet")
        frames.append(frame)
    comparisons={};guards={}
    for n,refs in {"BPSDC":["B","BPS","BDC","BPDC","BPSC","BPSD","mean"],"BPSDC24":["B","BPS24","BDC","BPSDC"],"BPS":["BP"],"BPS24":["BP24"],**{k:["B"] for k in preds if k not in ("B","BPSDC","BPSDC24","BPS","BPS24")}}.items():
        for ref in set(refs+["B"]):
            key=n+"/"+ref
            comparisons[key]=[paired_macro_bootstrap(frames,base=ref,candidate=n,block_days=b) for b in (7,14,28)]
            guards[key]=[(fid,k) for fid,m in metrics.items() for k,v in m[n].items() if v["value"]>1.05*m[ref][k]["value"]]
    def passes(k):
        b=comparisons[k][0]
        return b["score"]<=.9975 and sum(v<1 for v in b["fold_scores"])>=2 and b["ci95"][1]<1 and not guards[k]
    r=dict(experiment_id="R02",status="completed",passed=all(passes("BPSDC/"+ref) for ref in cfg["references"]),
           metrics=metrics,bootstrap=comparisons,guardrails=guards,replay_max_abs=checks,runtime_seconds=round(time.perf_counter()-tick,3),
           spring_evaluated=False,december_evaluated=False)
    save(out/"run_status.json",r)
    register(r)
    for cp in out.glob("F?_*.parquet"): cp.unlink()
    print("Completed",r["passed"])

if __name__=="__main__": main()
