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
    if any(x["experiment_id"]=="E029C" for x in rows):
        raise ValueError("Already registered")
    row=dict(experiment_id="E029C",hypothesis_id="H09",status="completed" if r["passed"] else "rejected",
        baseline_id="R11C.corrected",data_version="E029C fingerprint",train_cutoff="availability < cutoff",
        validation_folds="F1-F3",feature_set="R11C stress audit",
        model=r["winner"],hyperparameters="reference replay; 3h; variant="+r["winner"],seed=42,
        fit_policy="frozen fold-local",runtime_seconds=r["runtime_seconds"],artifact="experiments/results/E029C/run_status.json",
        notes="Replay only; stress scenarios excluded from ranking")
    for key in rd.fieldnames[12:22]:
        metric=key.replace("mae_","MAE_").replace("poisson_dev_","deviance_")
        if "total" not in key: metric+="_90"
        row[key]=np.mean([m[r["winner"]][metric]["value"] for m in r["metrics"].values()])
    with path.open("a",newline="") as f:
        csv.DictWriter(f,fieldnames=rd.fieldnames).writerow(row)
    subprocess.run([sys.executable,"scripts/update_metrics_summary.py"],check=True)

def main():
    tick=time.perf_counter()
    cfg=read("configs/e029.json")
    out=Path("experiments/results/E029C")
    cache=Path("experiments/results/E021/cache/base.parquet")
    sources=[cache,Path(__file__),*Path("src").glob("*.py"),*[Path("configs/"+k+".json") for k in ("e005","e029","e011_protocol","e015","e016")],Path("data/core_matches.parquet"),Path("data/open_matches.parquet")]
    feed=Path("data/feed1_events.parquet")
    sources.extend([feed,Path("experiments/results/R11C/run_status.json")])
    for k in ["R11C","E013"]:
        sources.extend(Path("experiments/results",k).glob("F?.parquet"))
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
    from src.event_inventory import lagged_profiles
    d=d.reset_index(drop=True)
    from src.final_solution import event_matrix
    from src.event_inventory import support
    from src.stress_history import shifted,rebuild_base
    from src.event_spatiotemporal import lagged_numeric
    from src.goal_quality import goal_blocks
    from src.learner_families import fit_family,predict_family
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import HistGradientBoostingRegressor
    matrix=event_matrix([feed],d)
    covered=(matrix.sum(axis=1).A1>0)[:,None]
    base=pd.read_parquet(cache)
    weights=read("experiments/results/R11C/run_status.json")["selection"]
    model=read("configs/e011_protocol.json")["model"]
    def prepare(x,b):
        groups=blocks(x,b,read("configs/e016.json"),read("configs/e015.json")["variants"]["step08_half180"])
        extra,_=ratings(x)
        full=design(groups,"BPSDC").join(list(extra.values()))
        quality,adjustment=goal_blocks(x,groups["S"])
        coverage=lagged_numeric(x,covered[x.index],["feed1_coverage"])
        def make(codes,index):
            common=full.loc[index].join(coverage).join(lagged_profiles(x,matrix[x.index],codes))
            return {"corners":common,"goals":common.join(quality).join(adjustment)}
        return make,groups
    make,groups=prepare(d,base)
    design_cols=set(design(groups,"BPSDC"))
    frames=[];metrics={};slices={}
    for f in read("configs/e005.json")["folds"]:
        fid=f["id"]
        start,end=pd.Timestamp(f["start"]),pd.Timestamp(f["end"])
        ids=h.index[h.availability_time<start]
        old=pd.read_parquet(f"experiments/results/R11C/{fid}.parquet")
        idx=old.index
        truth=h.loc[idx,list(TARGETS)]
        pd.testing.assert_frame_equal(old[list(TARGETS)],truth,check_dtype=False)
        frame=old[list(TARGETS)+["kickoff_utc"]].join(h[["league_id"]])
        preds={"leader":old[["corrected__"+t for t in TARGETS]].set_axis(TARGETS,axis=1)}
        reserve=pd.read_parquet(f"experiments/results/E013/{fid}.parquet").loc[idx]
        pd.testing.assert_frame_equal(reserve[list(TARGETS)],truth,check_dtype=False)
        preds["fallback"]=reserve[["elo_margin__"+t for t in TARGETS]].set_axis(TARGETS,axis=1)
        counts=support(matrix,np.flatnonzero((d.availability_time<start).to_numpy()))
        order=np.lexsort((np.arange(len(counts)),-counts))
        codes=order[counts[order]>0][:20].tolist()
        data=make(codes,ids.append(idx))
        scenarios={"replay":{k:v.loc[idx] for k,v in data.items()}}
        for mode in ("delay24","freeze"):
            print(fid,mode,flush=True)
            x=shifted(d,start,end,mode)
            b=rebuild_base(x,base,start)
            builder,_=prepare(x,b)
            scenarios[mode]=builder(codes,idx)
            del builder,b,x
        for label in ("no_feed","no_stats","no_both","no_ratings"):
            scenarios[label]={}
            for k,v in scenarios["replay"].items():
                a=v.copy()
                feed=[c for c in a if "event" in c or "feed1" in c]
                stats=[c for c in a if c.startswith("stat_")]
                ratings_cols=[c for c in a if c not in design_cols and c not in feed+stats]
                cols={"no_feed":feed,"no_stats":stats,"no_both":feed+stats,"no_ratings":ratings_cols}[label]
                assert cols
                a[cols]=np.nan
                scenarios[label][k]=a
        print(fid,"fitting",flush=True)
        for t in TARGETS:
            kind="goals" if "goals" in t else "corners"
            y=h.loc[ids,t].dropna()
            imp=SimpleImputer(strategy="median")
            train=imp.fit_transform(data[kind].loc[y.index])
            valid={n:imp.transform(v[kind]) for n,v in scenarios.items()}
            w=weights[fid][t]
            for name,weight in w.items():
                print(fid,t,name,flush=True)
                if name=="median":
                    bundle=("model",HistGradientBoostingRegressor(loss="absolute_error",early_stopping=False,**model).fit(train,y))
                elif name=="poisson_glm":
                    scaler=StandardScaler()
                    bundle=fit_family(name,scaler.fit_transform(train),y)
                else:
                    bundle=fit_family(name,train,y)
                for n,v in valid.items():
                    p=predict_family(bundle,scaler.transform(v) if name=="poisson_glm" else v)
                    preds.setdefault(n,pd.DataFrame(0.,index=idx,columns=TARGETS))
                    preds[n][t]+=weight*np.maximum(p,1e-6)
                del bundle
            del train,valid
        delta=float((preds["replay"]-preds["leader"]).abs().max().max())
        print(fid,"max delta",delta,flush=True)
        masks={"new_team":base.loc[idx,["home_history_matches","away_history_matches"]].min(axis=1)==0,
               "new_league":base.loc[idx,"league_history_matches"]==0,
               "unseen_league":~h.loc[idx,"league_id"].isin(h.loc[ids,"league_id"]),
               "missing_stats":groups["P"].loc[idx].fillna(0).min(axis=1)==0}
        slices[fid]={"delta":delta}
        for key,mask in masks.items():
            sub=idx[mask]
            item=slices[fid][key]={"n":len(sub)}
            if len(sub) and len(truth.loc[sub].dropna()):
                item["metrics"]={n:count_metrics(truth.loc[sub],p.loc[sub]) for n,p in preds.items()}
        metrics[fid]={}
        for n,p in preds.items():
            metrics[fid][n]=count_metrics(truth,p)
            for t in TARGETS:frame[n+"__"+t]=p[t]
        frame.to_parquet(out/f"{fid}.parquet")
        frames.append(frame)
        del data,scenarios
    boot={n:[paired_macro_bootstrap(frames,base="leader",candidate=n,block_days=b) for b in (7,14,28)] for n in preds if n!="leader"}
    report=dict(experiment_id="E029C",status="completed",winner="replay",passed=True,metrics=metrics,
                bootstrap=boot,slices=slices,runtime_seconds=time.perf_counter()-tick)
    save(out/"run_status.json",report)
    assert max(m["delta"] for m in slices.values())<1e-8
    register(report)
    print("E029C complete",flush=True)

if __name__=="__main__":main()
