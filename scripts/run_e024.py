"""Evaluate corner intensity and side allocation on fixed development folds."""
import csv,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]=str(min(16,os.cpu_count() or 1))
os.chdir(ROOT);sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from src.availability import attach_fixed_result_availability
from src.canonical_matches import build_canonical_matches
from src.count_metrics import TARGETS,count_metrics
from src.total_share import fit_total_share,predict_total_share,share_calibration
from src.research_diagnostics import paired_macro_bootstrap
CFG=json.loads((ROOT/"configs/e024.json").read_text())
MODEL=json.loads((ROOT/CFG["model_config"]).read_text())["model"]
FOLDS=json.loads((ROOT/CFG["folds_config"]).read_text())["folds"]
OUT=ROOT/"experiments/results/E024"
CORNERS=list(TARGETS[2:])

def save(p,x): p.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n")

def register(r):
    p=ROOT/"experiments/experiment_log.csv"
    with p.open(newline="") as f:
        rd=csv.DictReader(f);fields,rows=rd.fieldnames,list(rd)
    if any(x["experiment_id"]=="E024" for x in rows): raise ValueError("Already registered")
    row=dict.fromkeys(fields,"")
    row.update(experiment_id="E024",hypothesis_id="H10_H19",status="completed" if any(r["screened"].values()) else "rejected",
        baseline_id="E013.elo_margin",data_version="EDA SHA256 verified E011; E021 base cache",
        train_cutoff="fold-local availability",validation_folds="F1-F3",
        feature_set="Corner total/share; best="+r["best"],model="poisson_gbdt",
        hyperparameters="Poisson total; weighted binomial share; C=0.1; delay=3h; seed=42",seed="42",
        fit_policy="fold-local frozen GBDT",runtime_seconds=str(r["runtime_seconds"]),
        artifact="experiments/results/E024/run_status.json",notes="Complete-pair control and weighted share calibration included.")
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
    d=attach_fixed_result_availability(build_canonical_matches(opened,core),delay_hours=3)
    del opened
    base=pd.read_parquet(ROOT/"experiments/results/E021/cache/base.parquet")
    if set(base.index)!=set(d.match_id): raise ValueError("Base IDs mismatch")
    history=d.set_index("match_id")
    frames=[];metrics={};calibration={}
    for fold in FOLDS:
        fid=fold["id"];start,end=pd.Timestamp(fold["start"]),pd.Timestamp(fold["end"])
        ids=history.index[(history.kickoff_utc<start)&(history.availability_time<start)]
        truth=core.loc[(core.kickoff_utc>=start)&(core.kickoff_utc<end)].set_index("match_id").loc[:,list(TARGETS)]
        assert not ids.intersection(truth.index).size
        cp=OUT/f"{fid}.parquet";marker=OUT/f"{fid}.complete"
        if marker.exists() and cp.exists():
            frame=pd.read_parquet(cp)
            if not frame.loc[truth.index,list(TARGETS)].equals(truth): raise ValueError("Checkpoint mismatch")
            metrics[fid]={};calibration[fid]={}
            for n in ("control",*CFG["variants"]):
                pred=frame[[f"{n}__{t}" for t in TARGETS]].rename(columns={f"{n}__{t}":t for t in TARGETS})
                metrics[fid][n]=count_metrics(truth,pred)
                calibration[fid][n]=share_calibration(truth,pred)
            frames.append(frame)
            continue
        old=pd.read_parquet(ROOT/f"experiments/results/E013/{fid}.parquet")
        control=old.loc[truth.index,[f"elo_margin__{t}" for t in TARGETS]].rename(columns={f"elo_margin__{t}":t for t in TARGETS})
        frame=truth.join(history.loc[truth.index,["kickoff_utc","league_id"]])
        predictions={"control":control}
        x=base.loc[ids];y=history.loc[ids,CORNERS]
        pair=y.notna().all(axis=1)
        print("E024",fid,"paired training",int(pair.sum()),flush=True)
        independent=control.copy()
        for target in CORNERS:
            model=make_pipeline(SimpleImputer(strategy="median"),HistGradientBoostingRegressor(
                loss="poisson",early_stopping=False,**MODEL))
            model.fit(x.loc[pair],y.loc[pair,target])
            independent[target]=model.predict(base.loc[truth.index])
        predictions["independent_pairs"]=independent
        models=fit_total_share(x,y,MODEL)
        for name,corners in predict_total_share(models,base.loc[truth.index]).items():
            pred=control.copy()
            pred.loc[:,CORNERS]=corners
            predictions[name]=pred
        metrics[fid]={};calibration[fid]={}
        for name,pred in predictions.items():
            metrics[fid][name]=count_metrics(truth,pred)
            calibration[fid][name]=share_calibration(truth,pred)
            for t in TARGETS: frame[f"{name}__{t}"]=pred[t]
        frame.to_parquet(cp);marker.write_text("complete\n");frames.append(frame)
        del models
    boot={n:{ref:[paired_macro_bootstrap(frames,base=ref,candidate=n,block_days=b) for b in (7,14,28)]
             for ref in ("control","independent_pairs")} for n in CFG["variants"]}
    guards={n:[(fid,k) for fid,m in metrics.items() for k,v in m[n].items() if v["value"]/m["control"][k]["value"]>1.05]
            for n in boot}
    screened={n:bool(boot[n]["control"][0]["score"]<=.9975 and sum(s<1 for s in boot[n]["control"][0]["fold_scores"])>=2
                     and boot[n]["control"][0]["ci95"][1]<1 and not guards[n]) for n in boot}
    best=min(boot,key=lambda n:boot[n]["control"][0]["score"])
    result={"experiment_id":"E024","status":"completed","best":best,"screened":screened,"bootstrap":boot,
            "guardrails":guards,"metrics":metrics,"share_calibration":calibration,
            "runtime_seconds":round(time.perf_counter()-tick,3),"spring_evaluated":False,"december_evaluated":False}
    save(OUT/"run_status.json",result);register(result)
    print("E024 completed",best,screened,flush=True)

if __name__=="__main__": main()
