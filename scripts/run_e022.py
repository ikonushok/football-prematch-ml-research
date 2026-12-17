"""Evaluate provider fusion on identical core folds."""
import csv,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]=str(min(16,os.cpu_count() or 1))
os.chdir(ROOT);sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scipy import sparse
from src.availability import attach_fixed_result_availability
from src.canonical_matches import build_canonical_matches
from src.count_metrics import TARGETS,count_metrics
from src.event_inventory import lagged_profiles
from src.event_spatiotemporal import match_blocks,lagged_numeric
from src.poisson_gbdt import fit_poisson_gbdt_models,predict_poisson_gbdt_models
from src.research_diagnostics import paired_macro_bootstrap

CFG=json.loads((ROOT/"configs/e022.json").read_text())
MODEL=json.loads((ROOT/CFG["model_config"]).read_text())["model"]
FOLDS=json.loads((ROOT/CFG["folds_config"]).read_text())["folds"]
OUT=ROOT/"experiments/results/E022"


def save(p,x): p.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n")


def register(r):
    p=ROOT/"experiments/experiment_log.csv"
    with p.open(newline="") as f:
        rd=csv.DictReader(f);fields,rows=rd.fieldnames,list(rd)
    if any(x["experiment_id"]=="E022" for x in rows): raise ValueError("Already registered")
    row=dict.fromkeys(fields,"")
    row.update(experiment_id="E022",hypothesis_id="H18",status="completed" if any(r["screened"].values()) else "rejected",
        baseline_id="E013.elo_margin",data_version="EDA SHA256 verified E011; E019/E020 caches",
        train_cutoff="fold-local availability",validation_folds="F1-F3",
        feature_set="Provider fusion; best="+r["best"],model="poisson_gbdt",
        hyperparameters="top20 per feed; equal late fusion; delay=3h; seed=42",seed="42",
        fit_policy="fold-local frozen GBDT; fixed late fusion",runtime_seconds=str(r["runtime_seconds"]),
        artifact="experiments/results/E022/run_status.json",notes="Common coverage and provider dropout diagnostics included.")
    mapping={"mae_home_goals":"MAE_home_goals_90","mae_away_goals":"MAE_away_goals_90",
       "mae_home_corners":"MAE_home_corners_90","mae_away_corners":"MAE_away_corners_90",
       "poisson_dev_home_goals":"deviance_home_goals_90","poisson_dev_away_goals":"deviance_away_goals_90",
       "poisson_dev_home_corners":"deviance_home_corners_90","poisson_dev_away_corners":"deviance_away_corners_90",
       "mae_total_goals":"MAE_total_goals","mae_total_corners":"MAE_total_corners"}
    for col,metric in mapping.items(): row[col]=str(sum(v[r["best"]][metric]["value"] for v in r["metrics"].values())/len(FOLDS))
    rows.append(row)
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    subprocess.run([sys.executable,"scripts/update_metrics_summary.py"],check=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/"run_status.json").exists(): raise ValueError("Already complete")
    tick=time.perf_counter()
    filt=[("kickoff_utc","<",pd.Timestamp("2025-12-01"))]
    core=pd.read_parquet("data/core_matches.parquet",filters=filt)
    opened=pd.read_parquet("data/open_matches.parquet",filters=filt)
    d=attach_fixed_result_availability(build_canonical_matches(opened,core),delay_hours=3).reset_index(drop=True)
    del opened
    base=pd.read_parquet(ROOT/"experiments/results/E021/cache/base.parquet")
    if set(base.index)!=set(d.match_id): raise ValueError("Base cache ID mismatch")
    history=d.set_index("match_id")
    frames=[];metrics={};audit={}
    for fold in FOLDS:
        fid=fold["id"];start,end=pd.Timestamp(fold["start"]),pd.Timestamp(fold["end"])
        tr=np.flatnonzero(((d.kickoff_utc<start)&(d.availability_time<start)).to_numpy())
        ids=pd.Index(d.match_id.iloc[tr])
        truth=core.loc[(core.kickoff_utc>=start)&(core.kickoff_utc<end)].set_index("match_id").loc[:,list(TARGETS)]
        assert not ids.intersection(truth.index).size
        checkpoint=OUT/f"{fid}.parquet"
        marker=OUT/f"{fid}.complete"
        if marker.exists() and checkpoint.exists():
            frame=pd.read_parquet(checkpoint)
            if not frame.loc[truth.index,list(TARGETS)].equals(truth): raise ValueError("Checkpoint mismatch")
            metrics[fid]={n:count_metrics(truth,frame[[f"{n}__{t}" for t in TARGETS]].rename(
                columns={f"{n}__{t}":t for t in TARGETS})) for n in ("control","single1","single2","single3",*CFG["variants"])}
            audit[fid]={"reused":True,"common_n":int(frame.common_coverage.sum())}
            frames.append(frame)
            print("E022 reuse",fid,flush=True)
            continue
        old=pd.read_parquet(ROOT/f"experiments/results/E020/{fid}.parquet")
        frame=truth.join(history.loc[truth.index,["kickoff_utc","league_id"]])
        predictions={};features={};coverage={}
        for feed in (1,2,3):
            book=json.loads((ROOT/f"experiments/results/E019/feed{feed}_{fid}_codebook.json").read_text())
            codes=book["codes"][:20]
            fm=sparse.load_npz(ROOT/f"experiments/results/E019/cache/feed{feed}.npz")
            scalar=np.load(ROOT/f"experiments/results/E020/cache/feed{feed}_scalars.npy")
            available=(scalar[:,0]>0).astype(np.float32)
            cov=lagged_numeric(d,available[:,None],[f"f{feed}_coverage"])
            coverage[feed]=cov
            if codes:
                tm=[sparse.load_npz(ROOT/f"experiments/results/E020/cache/feed{feed}_{i}.npz") for i in range(4)]
                timeblock=match_blocks(tm,scalar,[],spatial=False)["time"]
                timed=lagged_numeric(d,timeblock,[f"f{feed}_time_{i}" for i in range(timeblock.shape[1])])
                freq=lagged_profiles(d,fm,codes).add_prefix(f"f{feed}_")
                features[feed]=freq.join(timed).join(cov)
                del tm,timeblock,timed,freq
            else:
                features[feed]=cov
            ref=f"single{feed}"
            predictions[ref]=old.loc[truth.index,[f"feed{feed}_time__{t}" for t in TARGETS]].rename(
                columns={f"feed{feed}_time__{t}":t for t in TARGETS})
            del fm
        predictions["control"]=old.loc[truth.index,[f"control__{t}" for t in TARGETS]].rename(
            columns={f"control__{t}":t for t in TARGETS})
        # A provider is usable when both teams have at least one released observation.
        usable=pd.DataFrame({f:(coverage[f].fillna(0)>0).all(axis=1) for f in (1,2,3)})
        frame["common_coverage"]=usable.loc[truth.index].all(axis=1)
        for f in (1,2,3): frame[f"coverage{f}"]=usable.loc[truth.index,f]
        for name,feeds in {"pair12":(1,2),"pair13":(1,3),"pair23":(2,3),"all":(1,2,3)}.items():
            f=base.join(pd.concat([features[k] for k in feeds],axis=1))
            print("E022",fid,name,len(f.columns),flush=True)
            models,cols=fit_poisson_gbdt_models(f.loc[ids].reset_index(),history.loc[ids,list(TARGETS)],
                feature_columns=list(f.columns),**MODEL)
            predictions[name]=predict_poisson_gbdt_models(models,f.loc[truth.index].reset_index(),
                feature_columns=cols).loc[truth.index]
            del f,models
        weights=usable.loc[truth.index].to_numpy(dtype=float)
        values=np.stack([predictions[f"single{f}"].to_numpy() for f in (1,2,3)],axis=1)
        denom=weights.sum(axis=1)
        blend=(values*weights[:,:,None]).sum(axis=1)/np.maximum(denom[:,None],1)
        blend[denom==0]=predictions["control"].to_numpy()[denom==0]
        predictions["late"]=pd.DataFrame(blend,index=truth.index,columns=TARGETS)
        # Fixed late fusion under a provider outage, without refitting.
        for dropped in (1,2,3):
            w=weights.copy();w[:,dropped-1]=0
            n=w.sum(axis=1)
            p=(values*w[:,:,None]).sum(axis=1)/np.maximum(n[:,None],1)
            p[n==0]=predictions["control"].to_numpy()[n==0]
            predictions[f"drop{dropped}"]=pd.DataFrame(p,index=truth.index,columns=TARGETS)
        metrics[fid]={}
        for name,pred in predictions.items():
            metrics[fid][name]=count_metrics(truth,pred)
            for t in TARGETS: frame[f"{name}__{t}"]=pred[t]
        audit[fid]={"train_n":len(tr),"common_n":int(frame.common_coverage.sum()),
            "coverage":{str(f):int(frame[f"coverage{f}"].sum()) for f in (1,2,3)}}
        frame.to_parquet(checkpoint);marker.write_text("complete\n")
        frames.append(frame)
        del features,coverage
    names=CFG["variants"]
    boot={n:{ref:[paired_macro_bootstrap(frames,base=ref,candidate=n,block_days=b) for b in (7,14,28)]
             for ref in ("control","single1","single2","single3")} for n in names}
    guards={n:[(fid,k,ref) for fid,m in metrics.items() for k,v in m[n].items()
               for ref in ("control","single1","single2","single3") if v["value"]/m[ref][k]["value"]>1.05] for n in names}
    # Select the strongest single by its overall score relative to E013.
    singles={f"single{i}":[paired_macro_bootstrap(frames,base="control",candidate=f"single{i}",block_days=7)][0]["score"] for i in (1,2,3)}
    strongest=min(singles,key=singles.get)
    screened={n:bool(not guards[n] and all(boot[n][ref][0]["score"]<=.9975 and
        sum(s<1 for s in boot[n][ref][0]["fold_scores"])>=2 and boot[n][ref][0]["ci95"][1]<1
        for ref in ("control",strongest))) for n in names}
    best=min(names,key=lambda n:boot[n]["control"][0]["score"])
    common=[f.loc[f.common_coverage] for f in frames]
    common_scores={}
    if all(len(f)>=30 for f in common):
        common_scores={n:paired_macro_bootstrap(common,base="control",candidate=n,block_days=7) for n in names}
    stress={f"drop{i}":paired_macro_bootstrap(frames,base="late",candidate=f"drop{i}",block_days=7)
            for i in (1,2,3)}
    result={"experiment_id":"E022","status":"completed","best":best,"strongest_single":strongest,
        "single_scores":singles,"screened":screened,"bootstrap":boot,"guardrails":guards,
        "metrics":metrics,"audit":audit,"common_coverage_scores":common_scores,"late_dropout":stress,
        "runtime_seconds":round(time.perf_counter()-tick,3),"spring_evaluated":False,"december_evaluated":False}
    save(OUT/"run_status.json",result);register(result)
    print("E022 completed",best,screened,flush=True)


if __name__=="__main__": main()
