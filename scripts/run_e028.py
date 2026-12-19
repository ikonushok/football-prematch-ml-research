"""Chronological OOF residual learning and ensemble evaluation."""
import csv,hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="4"
os.chdir(ROOT);sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from src.availability import attach_fixed_result_availability, released_labels
from src.canonical_matches import build_canonical_matches
from src.count_metrics import TARGETS,count_metrics
from src.corner_strength import corner_residual_features
from src.poisson_gbdt import fit_poisson_gbdt_models,predict_poisson_gbdt_models
from src.learner_families import fit_family,predict_family
from src.structural_poisson import StructuralPoisson
from src.temporal_hpo import inner_windows
from src.residual_ensemble import (ensemble_predictions,fit_residual,predict_residual,residual_correlations)
from src.research_diagnostics import paired_macro_bootstrap
CFG=json.loads((ROOT/"configs/e028.json").read_text())
MODEL=json.loads((ROOT/"configs/e011_protocol.json").read_text())["model"]
FOLDS=json.loads((ROOT/CFG["folds_config"]).read_text())["folds"]
OUT=ROOT/"experiments/results/E028R01"
NAMES=CFG["components"]

def save(p,x):
    tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n");tmp.replace(p)

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def register(r):
    p=ROOT/"experiments/experiment_log.csv"
    with p.open(newline="") as f:
        rd=csv.DictReader(f);fields,rows=rd.fieldnames,list(rd)
    if any(x["experiment_id"]=="E028R01" for x in rows): raise ValueError("Already registered")
    row=dict.fromkeys(fields,"")
    row.update(experiment_id="E028R01",hypothesis_id="H22",status="completed" if any(r["screened"].values()) else "rejected",
        baseline_id="E013.elo_margin",data_version="EDA SHA256 verified E011; E021 base cache",
        train_cutoff="fold-local availability",validation_folds="F1-F3",
        feature_set="Residual and ensemble; best="+r["best"],model="residual_ensemble",
        hyperparameters="3 OOF months; simplex weights; seed=42; delay=3h",seed="42",
        fit_policy="chronological OOF meta fit",runtime_seconds=str(r["runtime_seconds"]),
        artifact="experiments/results/E028R01/run_status.json",notes="Fixed-budget family comparison.")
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
    fingerprint={str(p):digest(ROOT/p) for p in (Path("configs/e028.json"),Path("configs/e005.json"),Path("src/availability.py"),
        Path("configs/e011_protocol.json"),Path("src/residual_ensemble.py"),Path("scripts/run_e028.py"),
        Path("experiments/results/E021/cache/base.parquet"),Path("data/core_matches.parquet"),Path("data/open_matches.parquet"))}
    manifest=OUT/"fingerprint.json"
    if manifest.exists() and json.loads(manifest.read_text())!=fingerprint: raise ValueError("Resume fingerprint mismatch")
    if not manifest.exists(): save(manifest,fingerprint)
    filt=[("kickoff_utc","<",pd.Timestamp("2025-12-01"))]
    core=pd.read_parquet("data/core_matches.parquet",filters=filt)
    opened=pd.read_parquet("data/open_matches.parquet",filters=filt)
    d=attach_fixed_result_availability(build_canonical_matches(opened,core),delay_hours=3)
    del opened
    base=pd.read_parquet(ROOT/"experiments/results/E021/cache/base.parquet")
    if set(base.index)!=set(d.match_id): raise ValueError("Base IDs mismatch")
    adjusted=base.join(corner_residual_features(d,base))
    history=d.set_index("match_id")
    def split(start,end):
        ids=history.index[(history.kickoff_utc<start)&(history.availability_time<start)]
        truth=core.loc[(core.kickoff_utc>=start)&(core.kickoff_utc<end)].set_index("match_id").loc[:,list(TARGETS)]
        assert not ids.intersection(truth.index).size
        return ids,truth
    def inner(start,end):
        ids,truth=split(start,end)
        x=base.loc[ids];v=base.loc[truth.index];y=history.loc[ids,list(TARGETS)]
        result={}
        for name,f in (("hist",base),("adjusted",adjusted)):
            models,cols=fit_poisson_gbdt_models(f.loc[ids].reset_index(),y,feature_columns=list(f.columns),**MODEL)
            result[name]=predict_poisson_gbdt_models(models,f.loc[truth.index].reset_index(),feature_columns=cols).loc[truth.index]
        imp=SimpleImputer(strategy="median")
        xx=imp.fit_transform(x);vv=imp.transform(v)
        cat=pd.DataFrame(index=truth.index,columns=list(TARGETS),dtype=float)
        for t in TARGETS:
            yy=y[t].to_numpy(dtype=float);ok=np.isfinite(yy)
            cat[t]=predict_family(fit_family("catboost",xx[ok],yy[ok]),vv)
        result["catboost"]=cat
        sp=StructuralPoisson(ridge=20,max_iter=400).fit(history.loc[ids].reset_index(),family="corners")
        structural=result["hist"].copy()
        corners=sp.predict(history.loc[truth.index].reset_index())
        structural.loc[:,list(TARGETS[2:])]=corners.loc[truth.index,list(TARGETS[2:])]
        result["structural"]=structural
        frame=truth.join(history.loc[truth.index,["kickoff_utc","league_id"]])
        for n,p in result.items():
            for t in TARGETS: frame[f"{n}__{t}"]=p[t]
        return frame

    frames=[];metrics={};weights={};correlations={}
    for fold in FOLDS:
        fid=fold["id"];start,end=pd.Timestamp(fold["start"]),pd.Timestamp(fold["end"])
        cp=OUT/f"{fid}.parquet";done=OUT/f"{fid}_complete.json"
        if cp.exists() and done.exists():
            frame=pd.read_parquet(cp);info=json.loads(done.read_text())
            weights[fid]=info["weights"];correlations[fid]=info["correlations"]
            print("E028R01 reuse outer",fid,flush=True)
        else:
            oof=[]
            for j,(a,b) in enumerate(inner_windows(start)):
                path=OUT/f"{fid}_inner{j}.parquet"
                if path.exists():
                    f=pd.read_parquet(path)
                    _,truth=split(a,b)
                    if not f.loc[truth.index,list(TARGETS)].equals(truth): raise ValueError("OOF mismatch")
                else:
                    print("E028R01",fid,"inner",j,flush=True)
                    f=inner(a,b)
                    tmp=path.with_suffix(".tmp");f.to_parquet(tmp);tmp.replace(path)
                oof.append(f)
            train=released_labels(pd.concat(oof),history,start)
            if not train.index.is_unique: raise ValueError("Duplicate OOF IDs")
            def component(frame,name):
                return frame[[f"{name}__{t}" for t in TARGETS]].rename(columns={f"{name}__{t}":t for t in TARGETS})
            train_y=train.loc[:,list(TARGETS)]
            train_p={n:component(train,n) for n in NAMES}
            _,truth=split(start,end)
            frame=truth.join(history.loc[truth.index,["kickoff_utc","league_id"]])
            def cached(exp,name):
                source=pd.read_parquet(ROOT/f"experiments/results/{exp}/{fid}.parquet")
                return component(source.loc[truth.index],name)
            test_p={"hist":cached("E013","elo_margin"),"adjusted":cached("E023","adjusted"),
                    "catboost":cached("E026","rich_catboost")}
            structural=test_p["hist"].copy()
            structural.loc[:,list(TARGETS[2:])]=cached("E025","structural_poisson").loc[:,list(TARGETS[2:])]
            test_p["structural"]=structural
            predictions,weights[fid]=ensemble_predictions(train_y,train_p,test_p,NAMES)
            print("E028R01",fid,"residual fit",flush=True)
            imp=SimpleImputer(strategy="median")
            # Feature state is as-of each match. Fit imputation only on OOF training rows.
            bx=pd.DataFrame(imp.fit_transform(base.loc[train.index]),index=train.index)
            bv=pd.DataFrame(imp.transform(base.loc[truth.index]),index=truth.index)
            models=fit_residual(bx,train_y,train_p["structural"])
            residual=predict_residual(models,bv,structural)
            predictions["residual"]=residual
            predictions["residual_blend"]=(residual+test_p["hist"])/2
            predictions.update(test_p)
            predictions["E013"]=test_p["hist"]
            predictions["E009"]=cached("E011","E009")
            correlations[fid]=residual_correlations(truth,test_p)
            for n,p in predictions.items():
                for t in TARGETS: frame[f"{n}__{t}"]=p[t]
            frame.to_parquet(cp)
            save(done,{"weights":weights[fid],"correlations":correlations[fid]})
        truth=frame.loc[:,list(TARGETS)]
        metrics[fid]={}
        variants=(*NAMES,"uniform","weighted",*[f"without_{n}" for n in NAMES],"residual","residual_blend","E013","E009")
        for n in variants:
            p=frame[[f"{n}__{t}" for t in TARGETS]].rename(columns={f"{n}__{t}":t for t in TARGETS})
            metrics[fid][n]=count_metrics(truth,p)
        frames.append(frame)
    candidates=("uniform","weighted",*[f"without_{n}" for n in NAMES],"residual","residual_blend")
    boot={n:{ref:[paired_macro_bootstrap(frames,base=ref,candidate=n,block_days=b) for b in (7,14,28)]
             for ref in (*NAMES,"E009")} for n in candidates}
    guards={n:[(fid,k) for fid,m in metrics.items() for k,v in m[n].items() if v["value"]/m["E013"][k]["value"]>1.05] for n in candidates}
    screened={n:bool(boot[n]["hist"][0]["score"]<=.9975 and sum(s<1 for s in boot[n]["hist"][0]["fold_scores"])>=2
                     and boot[n]["hist"][0]["ci95"][1]<1 and not guards[n]) for n in candidates}
    best=min(("uniform","weighted","residual","residual_blend"),key=lambda n:boot[n]["hist"][0]["score"])
    result={"experiment_id":"E028R01","status":"completed","best":best,"screened":screened,"bootstrap":boot,
            "guardrails":guards,"metrics":metrics,"weights":weights,"residual_correlations":correlations,
            "runtime_seconds":round(time.perf_counter()-tick,3),"spring_evaluated":False,"december_evaluated":False}
    save(OUT/"run_status.json",result);register(result)
    print("E028R01 completed",best,screened,flush=True)

if __name__=="__main__": main()
