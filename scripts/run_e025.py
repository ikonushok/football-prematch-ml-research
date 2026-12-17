"""Matched count models and joint distribution diagnostics for corners."""
import csv,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="2"
os.chdir(ROOT);sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from src.availability import attach_fixed_result_availability
from src.canonical_matches import build_canonical_matches
from src.count_metrics import TARGETS,count_metrics
from src.structural_poisson import StructuralPoisson
from src.count_distributions import (fit_count_glm,estimate_alpha,StructuralNB,
                                    fit_joint_diagnostics,joint_scores)
from src.research_diagnostics import paired_macro_bootstrap
CFG=json.loads((ROOT/"configs/e025.json").read_text())
FOLDS=json.loads((ROOT/CFG["folds_config"]).read_text())["folds"]
OUT=ROOT/"experiments/results/E025"
CORNERS=list(TARGETS[2:])

def save(p,x): p.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n")

def register(r):
    p=ROOT/"experiments/experiment_log.csv"
    with p.open(newline="") as f:
        rd=csv.DictReader(f);fields,rows=rd.fieldnames,list(rd)
    if any(x["experiment_id"]=="E025" for x in rows): raise ValueError("Already registered")
    row=dict.fromkeys(fields,"")
    row.update(experiment_id="E025",hypothesis_id="H08_H10",status="completed" if any(r["screened"].values()) else "rejected",
        baseline_id="E013.elo_margin",data_version="EDA SHA256 verified E011; E021 base cache",
        train_cutoff="fold-local availability",validation_folds="F1-F3",
        feature_set="Count distributions; best="+r["best"],model="poisson_nb_glm_structural",
        hyperparameters="matched Poisson/NB2; ridge=0.01/20; delay=3h; seed=42",seed="42",
        fit_policy="fold-local frozen GLM and structural models",runtime_seconds=str(r["runtime_seconds"]),
        artifact="experiments/results/E025/run_status.json",notes="Joint likelihood and dispersion diagnostics included.")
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
    frames=[];metrics={};diagnostics={}
    for fold in FOLDS:
        fid=fold["id"];start,end=pd.Timestamp(fold["start"]),pd.Timestamp(fold["end"])
        ids=history.index[(history.kickoff_utc<start)&(history.availability_time<start)]
        truth=core.loc[(core.kickoff_utc>=start)&(core.kickoff_utc<end)].set_index("match_id").loc[:,list(TARGETS)]
        assert not ids.intersection(truth.index).size
        cp=OUT/f"{fid}.parquet";marker=OUT/f"{fid}.complete";diag=OUT/f"{fid}_diagnostics.json"
        if marker.exists() and cp.exists() and diag.exists():
            frame=pd.read_parquet(cp)
            if not frame.loc[truth.index,list(TARGETS)].equals(truth): raise ValueError("Checkpoint mismatch")
            metrics[fid]={}
            for n in ("control",*CFG["variants"]):
                p=frame[[f"{n}__{t}" for t in TARGETS]].rename(columns={f"{n}__{t}":t for t in TARGETS})
                metrics[fid][n]=count_metrics(truth,p)
            diagnostics[fid]=json.loads(diag.read_text());frames.append(frame)
            continue
        old=pd.read_parquet(ROOT/f"experiments/results/E013/{fid}.parquet")
        control=old.loc[truth.index,[f"elo_margin__{t}" for t in TARGETS]].rename(columns={f"elo_margin__{t}":t for t in TARGETS})
        frame=truth.join(history.loc[truth.index,["kickoff_utc","league_id"]])
        predictions={"control":control}
        train=history.loc[ids];xt=base.loc[ids];xe=base.loc[truth.index]
        imputer=SimpleImputer(strategy="median");scaler=StandardScaler()
        x=scaler.fit_transform(imputer.fit_transform(xt))
        v=scaler.transform(imputer.transform(xe))
        x=np.column_stack([np.ones(len(x)),x]);v=np.column_stack([np.ones(len(v)),v])
        xpred={n:control.copy() for n in CFG["variants"]}
        diagnostics[fid]={"alpha":{}}
        train_predictions={}
        for target in CORNERS:
            y=train[target].to_numpy(dtype=float);ok=np.isfinite(y)
            print("E025",fid,"GLM",target,flush=True)
            beta=fit_count_glm(x[ok],y[ok])
            mu=np.exp(np.clip(x[ok] @ beta,-20,20))
            train_predictions[target]=np.exp(np.clip(x @ beta,-20,20))
            alpha=estimate_alpha(y[ok],mu)
            nb=fit_count_glm(x[ok],y[ok],alpha=alpha)
            xpred["glm_poisson"][target]=np.exp(np.clip(v @ beta,-20,20))
            xpred["glm_nb"][target]=np.exp(np.clip(v @ nb,-20,20))
            diagnostics[fid]["alpha"][target]=alpha
        pair=train[CORNERS].notna().all(axis=1).to_numpy()
        yy=train.loc[pair,CORNERS].to_numpy(dtype=float)
        mu=np.column_stack([train_predictions[t][pair] for t in CORNERS])
        print("E025",fid,"joint diagnostics",len(yy),flush=True)
        joint=fit_joint_diagnostics(yy,mu)
        ep=np.column_stack([xpred["glm_poisson"].loc[truth.index,t].to_numpy() for t in CORNERS])
        ey=truth[CORNERS].to_numpy(dtype=float);valid=np.isfinite(ey).all(axis=1)
        diagnostics[fid]["joint_parameters"]=joint
        diagnostics[fid]["joint_test_nll"]=joint_scores(ey[valid],ep[valid],joint)
        print("E025",fid,"structural Poisson/NB",flush=True)
        sp=StructuralPoisson(ridge=20,max_iter=400).fit(train.reset_index(),family="corners")
        sm=sp.predict(train.reset_index()).loc[:,CORNERS].to_numpy()
        alpha=estimate_alpha(yy.ravel(),sm[pair].ravel())
        sn=StructuralNB(ridge=20,max_iter=400).fit_from_poisson(train.reset_index(),sp,alpha)
        for name,model in (("structural_poisson",sp),("structural_nb",sn)):
            xpred[name].loc[:,CORNERS]=model.predict(history.loc[truth.index].reset_index()).loc[truth.index,CORNERS]
        diagnostics[fid]["structural_alpha"]=alpha
        diagnostics[fid]["structural_optimizers"]={"poisson":sp.diagnostics_,"nb":sn.diagnostics_}
        predictions.update(xpred)
        metrics[fid]={}
        for name,p in predictions.items():
            metrics[fid][name]=count_metrics(truth,p)
            for t in TARGETS: frame[f"{name}__{t}"]=p[t]
        frame.to_parquet(cp);save(diag,diagnostics[fid]);marker.write_text("complete\n");frames.append(frame)
    boot={n:[paired_macro_bootstrap(frames,base="control",candidate=n,block_days=b) for b in (7,14,28)]
          for n in CFG["variants"]}
    matched={family:[paired_macro_bootstrap(frames,base=family+"_poisson",candidate=family+"_nb",block_days=b)
                    for b in (7,14,28)] for family in ("glm","structural")}
    guards={n:[(fid,k) for fid,m in metrics.items() for k,v in m[n].items() if v["value"]/m["control"][k]["value"]>1.05]
            for n in boot}
    screened={n:bool(b[0]["score"]<=.9975 and sum(s<1 for s in b[0]["fold_scores"])>=2
                     and b[0]["ci95"][1]<1 and not guards[n]) for n,b in boot.items()}
    best=min(boot,key=lambda n:boot[n][0]["score"])
    result={"experiment_id":"E025","status":"completed","best":best,"screened":screened,"bootstrap":boot,
            "matched_nb_vs_poisson":matched,"guardrails":guards,"metrics":metrics,"diagnostics":diagnostics,
            "runtime_seconds":round(time.perf_counter()-tick,3),"spring_evaluated":False,"december_evaluated":False}
    save(OUT/"run_status.json",result);register(result)
    print("E025 completed",best,screened,flush=True)

if __name__=="__main__": main()
