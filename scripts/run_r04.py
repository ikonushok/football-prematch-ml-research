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
    if any(x["experiment_id"]=="R04" for x in rows):
        raise ValueError("Already registered")
    row=dict(experiment_id="R04",hypothesis_id="H13",status="completed" if r["passed"] else "rejected",
        baseline_id="R02.BPSDC",data_version="R04 fingerprint",train_cutoff="availability < cutoff",
        validation_folds="F1-F3",feature_set="R02 + Pi, Berrar adaptation, PageRank, Massey",
        model="poisson_gbdt",hyperparameters="E013 fixed; 3h; monthly graph snapshots",seed=42,
        fit_policy="frozen fold-local",runtime_seconds=r["runtime_seconds"],artifact="experiments/results/R04/run_status.json",
        notes="Primary vs R02")
    for key in rd.fieldnames[12:22]:
        metric=key.replace("mae_","MAE_").replace("poisson_dev_","deviance_")
        if "total" not in key: metric+="_90"
        row[key]=np.mean([m["full_plus_all"][metric]["value"] for m in r["metrics"].values()])
    with path.open("a",newline="") as f:
        csv.DictWriter(f,fieldnames=rd.fieldnames).writerow(row)
    subprocess.run([sys.executable,"scripts/update_metrics_summary.py"],check=True)

def main():
    tick=time.perf_counter()
    cfg=read("configs/r04.json")
    out=Path("experiments/results/R04")
    cache=Path("experiments/results/E021/cache/base.parquet")
    sources=[cache,Path(__file__),*Path("src").glob("*.py"),*[Path("configs/"+k+".json") for k in ("e005","r04","e011_protocol","e015","e016")],Path("data/core_matches.parquet"),Path("data/open_matches.parquet")]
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
    from src.team_score_state import build_score_states
    from sklearn.metrics import mean_poisson_deviance
    base=pd.read_parquet(cache)
    extra,segments=ratings(d)
    print("Graph and online ratings ready",flush=True)
    groups=blocks(d,base,read("configs/e016.json"),read("configs/e015.json")["variants"]["step08_half180"])
    full=design(groups,"BPSDC")
    reduced=base.drop(columns=[k for k in base if k.startswith("elo_margin_")])
    model=read("configs/e011_protocol.json")["model"]
    folds=read("configs/e005.json")["folds"]
    scores={f["id"]:{} for f in folds}
    states={}
    for step in cfg["steps"]:
        print("Dynamic step",step,flush=True)
        states[step],means=build_score_states(d,base,step=step,half_life_days=180)
        for f in folds:
            start=pd.Timestamp(f["start"])
            ids=h.index[h.is_core_match & (h.kickoff_utc>=start-pd.DateOffset(months=3)) & (h.availability_time<start)]
            losses=[]
            for t in TARGETS:
                y=h.loc[ids,t].dropna()
                losses.append(mean_poisson_deviance(y,means.loc[y.index,t]))
            scores[f["id"]][step]=float(np.mean(losses))
    frames=[];metrics={};chosen={};slices={}
    for f in folds:
        fid=f["id"]
        start,end=pd.Timestamp(f["start"]),pd.Timestamp(f["end"])
        ids=h.index[h.availability_time<start]
        truth=core.loc[(core.kickoff_utc>=start)&(core.kickoff_utc<end)].set_index("match_id")[list(TARGETS)]
        assert not ids.intersection(truth.index).size
        frame=truth.join(h.loc[truth.index,["kickoff_utc","league_id"]]).join(segments)
        old=pd.read_parquet(f"experiments/results/R02/{fid}.parquet").loc[truth.index]
        pd.testing.assert_frame_equal(old[list(TARGETS)],truth)
        preds={n:old[[n+"__"+t for t in TARGETS]].set_axis(TARGETS,axis=1) for n in ("B","BPSDC")}
        chosen[fid]=min(scores[fid],key=scores[fid].get)
        def variants():
            for k,x in extra.items():
                yield "replace_"+k,reduced.join(x)
                yield "add_"+k,base.join(x)
                yield "full_"+k,full.join(x)
            yield "full_plus_all",full.join(list(extra.values()))
            tuned=full.copy()
            tuned[groups["D"].columns]=states[chosen[fid]].loc[tuned.index]
            yield "tuned",tuned
        for n,x in variants():
            cp=out/f"{fid}_{n}.parquet"
            if cp.exists():
                preds[n]=pd.read_parquet(cp)
                continue
            print(fid,n,len(x.columns),flush=True)
            models,cols=fit_poisson_gbdt_models(x.loc[ids].reset_index(),h.loc[ids,list(TARGETS)],feature_columns=list(x),**model)
            pred=predict_poisson_gbdt_models(models,x.loc[truth.index].reset_index(),feature_columns=cols).loc[truth.index]
            tmp=cp.with_suffix(".tmp")
            pred.to_parquet(tmp);tmp.replace(cp)
            preds[n]=pred
            del models
        metrics[fid]={}
        for n,p in preds.items():
            metrics[fid][n]=count_metrics(truth,p)
            for t in TARGETS: frame[n+"__"+t]=p[t]
        slices[fid]={}
        for key,mask in {"new":frame.history_n==0,"short":frame.history_n.between(1,5),
                         "established":frame.history_n>5,"change":frame.league_change}.items():
            idx=frame.index[mask]
            item=slices[fid][key]={"n":len(idx)}
            if len(idx)>=30 and truth.loc[idx].dropna().shape[0]>=1:
                item["metrics"]={n:count_metrics(truth.loc[idx],p.loc[idx]) for n,p in preds.items()}
        frame.to_parquet(out/f"{fid}.parquet")
        frames.append(frame)
    boot={};guard={}
    for n in preds:
        if n in ("B","BPSDC"):continue
        ref="B" if n.startswith(("replace_","add_")) else "BPSDC"
        boot[n]=[paired_macro_bootstrap(frames,base=ref,candidate=n,block_days=b) for b in (7,14,28)]
        guard[n]=[(fid,k) for fid,m in metrics.items() for k,v in m[n].items() if v["value"]>1.05*m[ref][k]["value"]]
    n=cfg["primary"];b=boot[n][0]
    passed=b["score"]<=.9975 and sum(x<1 for x in b["fold_scores"])>=2 and b["ci95"][1]<1 and not guard[n]
    report=dict(experiment_id="R04",status="completed",passed=passed,metrics=metrics,bootstrap=boot,
                guardrails=guard,inner=scores,steps=chosen,segments=slices,runtime_seconds=round(time.perf_counter()-tick,3))
    save(out/"run_status.json",report)
    register(report)
    for cp in out.glob("F?_*.parquet"): cp.unlink()
    print("R04 completed",b)

if __name__=="__main__":main()
