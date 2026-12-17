"""Fixed-budget learner matrix on identical temporal folds."""
import csv,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="4"
os.chdir(ROOT);sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from src.availability import attach_fixed_result_availability
from src.canonical_matches import build_canonical_matches
from src.count_metrics import TARGETS,count_metrics
from src.learner_families import compact_columns,fit_family,predict_family
from src.research_diagnostics import paired_macro_bootstrap
CFG=json.loads((ROOT/"configs/e026.json").read_text())
FOLDS=json.loads((ROOT/CFG["folds_config"]).read_text())["folds"]
OUT=ROOT/"experiments/results/E026"

def save(p,x): p.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n")

def register(r):
    p=ROOT/"experiments/experiment_log.csv"
    with p.open(newline="") as f:
        rd=csv.DictReader(f);fields,rows=rd.fieldnames,list(rd)
    if any(x["experiment_id"]=="E026" for x in rows): raise ValueError("Already registered")
    row=dict.fromkeys(fields,"")
    row.update(experiment_id="E026",hypothesis_id="H20",status="completed" if any(r["screened"].values()) else "rejected",
        baseline_id="E013.elo_margin",data_version="EDA SHA256 verified E011; E021 base cache",
        train_cutoff="fold-local availability",validation_folds="F1-F3",
        feature_set="Learner families; best="+r["best"],model="learner_family_matrix",
        hyperparameters="fixed 120 rounds; seed=42; delay=3h",seed="42",
        fit_policy="fold-local frozen learners",runtime_seconds=str(r["runtime_seconds"]),
        artifact="experiments/results/E026/run_status.json",notes="Fixed-budget family comparison.")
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
    sets={"compact":compact_columns(base.columns),"rich":list(base.columns)}
    names=[f"{fs}_{family}" for fs in sets for family in CFG["families"]]
    frames=[];metrics={};cost={};calibration={}
    for fold in FOLDS:
        fid=fold["id"];start,end=pd.Timestamp(fold["start"]),pd.Timestamp(fold["end"])
        ids=history.index[(history.kickoff_utc<start)&(history.availability_time<start)]
        truth=core.loc[(core.kickoff_utc>=start)&(core.kickoff_utc<end)].set_index("match_id").loc[:,list(TARGETS)]
        assert not ids.intersection(truth.index).size
        cp=OUT/f"{fid}.parquet";marker=OUT/f"{fid}.complete";dp=OUT/f"{fid}_diagnostics.json"
        if marker.exists() and cp.exists() and dp.exists():
            frame=pd.read_parquet(cp)
            if not frame.loc[truth.index,list(TARGETS)].equals(truth): raise ValueError("Checkpoint mismatch")
            diag=json.loads(dp.read_text());cost[fid]=diag["cost"];calibration[fid]=diag["calibration"]
        else:
            old=pd.read_parquet(ROOT/f"experiments/results/E013/{fid}.parquet")
            control=old.loc[truth.index,[f"elo_margin__{t}" for t in TARGETS]].rename(columns={f"elo_margin__{t}":t for t in TARGETS})
            frame=truth.join(history.loc[truth.index,["kickoff_utc","league_id"]])
            for t in TARGETS: frame[f"control__{t}"]=control[t]
            cost[fid]={};calibration[fid]={}
            for fs,columns in sets.items():
                imp=SimpleImputer(strategy="median")
                x=imp.fit_transform(base.loc[ids,columns]);v=imp.transform(base.loc[truth.index,columns])
                scaler=StandardScaler()
                xs=scaler.fit_transform(x);vs=scaler.transform(v)
                for family in CFG["families"]:
                    name=f"{fs}_{family}"
                    print("E026",fid,name,flush=True)
                    p=pd.DataFrame(index=truth.index,columns=list(TARGETS),dtype=float)
                    timings={}
                    for target in TARGETS:
                        y=history.loc[ids,target].to_numpy(dtype=float);ok=np.isfinite(y)
                        xx,vv=(xs,vs) if family=="poisson_glm" else (x,v)
                        t0=time.perf_counter()
                        model=fit_family(family,xx[ok],y[ok])
                        t1=time.perf_counter()
                        p[target]=predict_family(model,vv)
                        timings[target]={"fit_s":round(t1-t0,3),"predict_s":round(time.perf_counter()-t1,3)}
                        del model
                    cost[fid][name]=timings
                    calibration[fid][name]={}
                    for target in TARGETS:
                        frame[f"{name}__{target}"]=p[target]
                        ok=truth[target].notna()
                        calibration[fid][name][target]=float((p.loc[ok,target]-truth.loc[ok,target]).mean())
            frame.to_parquet(cp)
            save(dp,{"cost":cost[fid],"calibration":calibration[fid]});marker.write_text("complete\n")
        metrics[fid]={}
        for name in ("control",*names):
            p=frame[[f"{name}__{t}" for t in TARGETS]].rename(columns={f"{name}__{t}":t for t in TARGETS})
            metrics[fid][name]=count_metrics(truth,p)
        frames.append(frame)
    boot={n:[paired_macro_bootstrap(frames,base="control",candidate=n,block_days=b) for b in (7,14,28)] for n in names}
    guards={n:[(fid,k) for fid,m in metrics.items() for k,v in m[n].items() if v["value"]/m["control"][k]["value"]>1.05] for n in names}
    screened={n:bool(b[0]["score"]<=.9975 and sum(s<1 for s in b[0]["fold_scores"])>=2 and b[0]["ci95"][1]<1 and not guards[n]) for n,b in boot.items()}
    best=min(names,key=lambda n:boot[n][0]["score"])
    result={"experiment_id":"E026","status":"completed","best":best,"screened":screened,"bootstrap":boot,
            "guardrails":guards,"metrics":metrics,"cost":cost,"calibration_bias":calibration,
            "feature_counts":{k:len(v) for k,v in sets.items()},
            "runtime_seconds":round(time.perf_counter()-tick,3),"spring_evaluated":False,"december_evaluated":False}
    save(OUT/"run_status.json",result);register(result)
    print("E026 completed",best,screened,flush=True)

if __name__=="__main__": main()
