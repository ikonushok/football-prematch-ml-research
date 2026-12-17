"""Supplementary learner families and shared-side comparison."""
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
CFG=json.loads((ROOT/"configs/e026b.json").read_text())
FOLDS=json.loads((ROOT/CFG["folds_config"]).read_text())["folds"]
OUT=ROOT/"experiments/results/E026B"

def save(p,x): p.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n")

from src.learner_families import mirror_matrix,AdditiveBasis,fit_tweedie
from src.count_distributions import fit_count_glm
from src.corner_strength import corner_residual_features

def register(r):
    p=ROOT/"experiments/experiment_log.csv"
    with p.open(newline="") as f:
        rd=csv.DictReader(f);fields,rows=rd.fieldnames,list(rd)
    if any(x["experiment_id"]=="E026B" for x in rows): raise ValueError("Already registered")
    row=dict.fromkeys(fields,"")
    row.update(experiment_id="E026B",hypothesis_id="H20",status="completed" if any(r["screened"].values()) else "rejected",
        baseline_id="E013.elo_margin",data_version="EDA SHA256 verified E011; E021 base cache",
        train_cutoff="fold-local availability",validation_folds="F1-F3",
        feature_set="Family extensions; best="+r["best"],model="learner_family_matrix",
        hyperparameters="GAM hinges; Tweedie 1.5; shared Hist; corner CatBoost; seed=42; delay=3h",seed="42",
        fit_policy="fold-local frozen learners",runtime_seconds=str(r["runtime_seconds"]),
        artifact="experiments/results/E026B/run_status.json",notes="Fixed-budget family comparison.")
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
    adjusted=corner_residual_features(d,base)
    history=d.set_index("match_id");columns=list(base.columns)
    selected=[i for i,c in enumerate(columns) if "_ewma_" in c]
    frames=[];metrics={};cost={}
    for fold in FOLDS:
        fid=fold["id"];start,end=pd.Timestamp(fold["start"]),pd.Timestamp(fold["end"])
        ids=history.index[(history.kickoff_utc<start)&(history.availability_time<start)]
        truth=core.loc[(core.kickoff_utc>=start)&(core.kickoff_utc<end)].set_index("match_id").loc[:,list(TARGETS)]
        assert not ids.intersection(truth.index).size
        cp=OUT/f"{fid}.parquet";marker=OUT/f"{fid}.complete";dp=OUT/f"{fid}_diagnostics.json"
        if marker.exists() and cp.exists() and dp.exists():
            frame=pd.read_parquet(cp)
            if not frame.loc[truth.index,list(TARGETS)].equals(truth): raise ValueError("Checkpoint mismatch")
            cost[fid]=json.loads(dp.read_text())
        else:
            old=pd.read_parquet(ROOT/f"experiments/results/E013/{fid}.parquet")
            cat=pd.read_parquet(ROOT/f"experiments/results/E026/{fid}.parquet")
            control=old.loc[truth.index,[f"elo_margin__{t}" for t in TARGETS]].rename(columns={f"elo_margin__{t}":t for t in TARGETS})
            frame=truth.join(history.loc[truth.index,["kickoff_utc","league_id"]])
            for t in TARGETS: frame[f"control__{t}"]=control[t]
            preds={n:control.copy() for n in CFG["variants"]}
            cost[fid]={}
            imp=SimpleImputer(strategy="median")
            x=imp.fit_transform(base.loc[ids,columns]);v=imp.transform(base.loc[truth.index,columns])
            scaler=StandardScaler()
            xs=scaler.fit_transform(x);vs=scaler.transform(v)
            basis=AdditiveBasis().fit(xs,selected)
            gx=basis.transform(xs);gv=basis.transform(vs)
            gs=StandardScaler()
            gx=gs.fit_transform(gx);gv=gs.transform(gv)
            for name in ("gam","tweedie"):
                t0=time.perf_counter()
                print("E026B",fid,name,flush=True)
                for target in TARGETS:
                    y=history.loc[ids,target].to_numpy(dtype=float);ok=np.isfinite(y)
                    if name=="gam":
                        beta=fit_count_glm(np.column_stack([np.ones(ok.sum()),gx[ok]]),y[ok])
                        design=gv
                    else:
                        beta=fit_tweedie(xs[ok],y[ok]);design=vs
                    preds[name][target]=np.exp(np.clip(np.column_stack([np.ones(len(design)),design]) @ beta,-20,20))
                cost[fid][name]=round(time.perf_counter()-t0,3)
            # Mirror the imputed features using the same fitted imputer on original columns.
            xm=pd.DataFrame(mirror_matrix(base.loc[ids,columns].fillna(pd.Series(imp.statistics_,index=columns)),columns))
            vm=pd.DataFrame(mirror_matrix(base.loc[truth.index,columns].fillna(pd.Series(imp.statistics_,index=columns)),columns))
            t0=time.perf_counter()
            for h,a in (TARGETS[:2],TARGETS[2:]):
                yh=history.loc[ids,h].to_numpy(dtype=float);ya=history.loc[ids,a].to_numpy(dtype=float)
                okh=np.isfinite(yh);oka=np.isfinite(ya)
                xx=np.column_stack([np.vstack([x[okh],xm.to_numpy()[oka]]),np.r_[np.ones(okh.sum()),np.zeros(oka.sum())]])
                model=fit_family("hist",xx,np.r_[yh[okh],ya[oka]])
                preds["shared_hist"][h]=predict_family(model,np.column_stack([v,np.ones(len(v))]))
                preds["shared_hist"][a]=predict_family(model,np.column_stack([vm.to_numpy(),np.zeros(len(v))]))
            cost[fid]["shared_hist"]=round(time.perf_counter()-t0,3)
            t0=time.perf_counter()
            for t in TARGETS:
                preds["corner_catboost"][t]=cat.loc[truth.index,f"rich_catboost__{t}"]
            extra=base.join(adjusted)
            imp2=SimpleImputer(strategy="median")
            xx=imp2.fit_transform(extra.loc[ids]);vv=imp2.transform(extra.loc[truth.index])
            for target in TARGETS[2:]:
                y=history.loc[ids,target].to_numpy(dtype=float);ok=np.isfinite(y)
                model=fit_family("catboost",xx[ok],y[ok])
                preds["corner_catboost"][target]=predict_family(model,vv)
            cost[fid]["corner_catboost"]=round(time.perf_counter()-t0,3)
            for n,p in preds.items():
                for t in TARGETS: frame[f"{n}__{t}"]=p[t]
            frame.to_parquet(cp);save(dp,cost[fid]);marker.write_text("complete\n")
        metrics[fid]={}
        for n in ("control",*CFG["variants"]):
            p=frame[[f"{n}__{t}" for t in TARGETS]].rename(columns={f"{n}__{t}":t for t in TARGETS})
            metrics[fid][n]=count_metrics(truth,p)
        frames.append(frame)
    boot={n:[paired_macro_bootstrap(frames,base="control",candidate=n,block_days=b) for b in (7,14,28)] for n in CFG["variants"]}
    guards={n:[(fid,k) for fid,m in metrics.items() for k,v in m[n].items() if v["value"]/m["control"][k]["value"]>1.05]
            for n in boot}
    screened={n:bool(b[0]["score"]<=.9975 and sum(s<1 for s in b[0]["fold_scores"])>=2 and b[0]["ci95"][1]<1 and not guards[n]) for n,b in boot.items()}
    best=min(boot,key=lambda n:boot[n][0]["score"])
    result={"experiment_id":"E026B","status":"completed","best":best,"screened":screened,"bootstrap":boot,
            "guardrails":guards,"metrics":metrics,"cost":cost,"runtime_seconds":round(time.perf_counter()-tick,3),
            "spring_evaluated":False,"december_evaluated":False}
    save(OUT/"run_status.json",result);register(result)
    print("E026B completed",best,screened,flush=True)

if __name__=="__main__": main()
