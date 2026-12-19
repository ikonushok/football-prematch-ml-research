"""Nested chronological HPO with resumable completed trials."""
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
from src.temporal_hpo import inner_windows,metric_ratio,fit_four
from src.research_diagnostics import paired_macro_bootstrap
CFG=json.loads((ROOT/"configs/e027.json").read_text())
FOLDS=json.loads((ROOT/CFG["folds_config"]).read_text())["folds"]
OUT=ROOT/"experiments/results/E027R01"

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
    if any(x["experiment_id"]=="E027R01" for x in rows): raise ValueError("Already registered")
    row=dict.fromkeys(fields,"")
    row.update(experiment_id="E027R01",hypothesis_id="H21",status="completed" if any(r["screened"].values()) else "rejected",
        baseline_id="E013.elo_margin",data_version="EDA SHA256 verified E011; E021 base cache",
        train_cutoff="fold-local availability",validation_folds="F1-F3",
        feature_set="Temporal HPO; best="+r["best"],model="temporal_hpo",
        hyperparameters="8 configs/family; 3 inner months; seed=42; delay=3h",seed="42",
        fit_policy="fold-local frozen learners",runtime_seconds=str(r["runtime_seconds"]),
        artifact="experiments/results/E027R01/run_status.json",notes="Fixed-budget family comparison.")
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
    fingerprint={str(p):digest(ROOT/p) for p in (Path("configs/e027.json"),Path("configs/e005.json"),Path("src/availability.py"),
        Path("src/temporal_hpo.py"),Path("scripts/run_e027.py"),Path("experiments/results/E021/cache/base.parquet"),
        Path("data/core_matches.parquet"),Path("data/open_matches.parquet"))}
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
    history=d.set_index("match_id")
    def window(start,end,decision=None):
        ids=history.index[(history.kickoff_utc<start)&(history.availability_time<start)]
        truth=core.loc[(core.kickoff_utc>=start)&(core.kickoff_utc<end)].set_index("match_id").loc[:,list(TARGETS)]
        if decision is not None: truth=released_labels(truth,history,decision)
        assert not ids.intersection(truth.index).size
        imp=SimpleImputer(strategy="median")
        x=pd.DataFrame(imp.fit_transform(base.loc[ids]),index=ids)
        v=pd.DataFrame(imp.transform(base.loc[truth.index]),index=truth.index)
        return x,history.loc[ids,list(TARGETS)],v,truth

    frames=[];metrics={};selections={};curves={}
    for fold in FOLDS:
        fid=fold["id"];start,end=pd.Timestamp(fold["start"]),pd.Timestamp(fold["end"])
        cp=OUT/f"{fid}.parquet";done=OUT/f"{fid}_complete.json"
        if cp.exists() and done.exists():
            frame=pd.read_parquet(cp);info=json.loads(done.read_text())
            selections[fid]=info["selection"];curves[fid]=info["curves"]
            print("E027R01 reuse outer",fid,flush=True)
        else:
            log=OUT/f"{fid}_trials.jsonl";cache={}
            if log.exists():
                for line in log.read_text().splitlines():
                    rec=json.loads(line);cache[rec["key"]]=rec
            def trial(key,family,params,x,y,v,truth,reference=None,seed=42):
                if key in cache: return cache[key]["metrics"]
                t0=time.perf_counter()
                p=fit_four(family,params,x,y,v,seed=seed)
                m=count_metrics(truth,p)
                rec={"key":key,"family":family,"params":params,"seed":seed,"n_train":len(x),
                     "n_validation":len(v),"seconds":round(time.perf_counter()-t0,3),"metrics":m}
                if reference is not None: rec["score"]=metric_ratio(m,reference)
                with log.open("a") as f: f.write(json.dumps(rec,allow_nan=False)+"\n")
                cache[key]=rec
                print("E027R01",fid,key,round(rec.get("score",1.),6),flush=True)
                return m

            windows=inner_windows(start)
            inner={};last_data=None
            # Screen all configurations on the latest month.
            a,b=windows[-1];x,y,v,truth=window(a,b,start)
            baseline=trial("inner2_hist_0","hist",CFG["families"]["hist"][0],x,y,v,truth)
            for family,configs in CFG["families"].items():
                inner[family]={}
                for i,params in enumerate(configs):
                    m=trial(f"inner2_{family}_{i}",family,params,x,y,v,truth,baseline)
                    inner[family][i]=[metric_ratio(m,baseline)]
            shortlist={family:sorted(scores,key=lambda i:(scores[i][0],i))[:2] for family,scores in inner.items()}
            for j,(a,b) in enumerate(windows[:-1]):
                del x,y,v,truth
                x,y,v,truth=window(a,b,start)
                baseline=trial(f"inner{j}_hist_0","hist",CFG["families"]["hist"][0],x,y,v,truth)
                for family,indices in shortlist.items():
                    for i in indices:
                        m=trial(f"inner{j}_{family}_{i}",family,CFG["families"][family][i],x,y,v,truth,baseline)
                        inner[family][i].append(metric_ratio(m,baseline))
            scores={family:{i:float(np.mean(inner[family][i])) for i in inds} for family,inds in shortlist.items()}
            winners={family:min(vals,key=lambda i:(vals[i],i)) for family,vals in scores.items()}
            selected=min(winners,key=lambda f:(scores[f][winners[f]],f!="hist"))
            selection={"family":selected,"index":winners[selected],"family_winners":winners,
                       "inner_scores":{f:{str(i):s for i,s in vals.items()} for f,vals in scores.items()},
                       "windows":[[str(a),str(b)] for a,b in windows]}
            del x,y,v,truth
            # Learning curves and stochastic sensitivity use the latest inner month only.
            a,b=windows[-1];x,y,v,truth=window(a,b,start)
            params=CFG["families"][selected][winners[selected]]
            order=history.loc[x.index].sort_values(["kickoff_utc"],kind="stable").index
            curve={}
            for fraction in (.25,.5):
                subset=order[-max(1,int(len(order)*fraction)):]
                m=trial(f"curve_{fraction}",selected,params,x.loc[subset],y.loc[subset],v,truth)
                curve[str(fraction)]={"n":len(subset),"metrics":m}
            m=trial(f"inner2_{selected}_{winners[selected]}",selected,params,x,y,v,truth)
            curve["1.0"]={"n":len(x),"metrics":m}
            ci=winners["catboost"];cpms=CFG["families"]["catboost"][ci]
            seeds={}
            for seed in (42,43,44):
                m=trial(f"seed_cat_{ci}_{seed}","catboost",cpms,x,y,v,truth,seed=seed)
                seeds[str(seed)]=m
            curve["catboost_seeds"]=seeds
            del x,y,v,truth
            curves[fid]=curve;selections[fid]=selection
            x,y,v,truth=window(start,end)
            old=pd.read_parquet(ROOT/f"experiments/results/E013/{fid}.parquet")
            control=old.loc[truth.index,[f"elo_margin__{t}" for t in TARGETS]].rename(columns={f"elo_margin__{t}":t for t in TARGETS})
            frame=truth.join(history.loc[truth.index,["kickoff_utc","league_id"]])
            preds={"control":control}
            for family,i in winners.items():
                print("E027R01",fid,"outer",family,i,flush=True)
                preds[family]=fit_four(family,CFG["families"][family][i],x,y,v)
            preds["selected"]=preds[selected]
            for name,p in preds.items():
                for t in TARGETS: frame[f"{name}__{t}"]=p[t]
            frame.to_parquet(cp);save(done,{"selection":selection,"curves":curve})
            del x,y,v,truth
        truth=frame.loc[:,list(TARGETS)]
        metrics[fid]={}
        for n in ("control","hist","catboost","selected"):
            p=frame[[f"{n}__{t}" for t in TARGETS]].rename(columns={f"{n}__{t}":t for t in TARGETS})
            metrics[fid][n]=count_metrics(truth,p)
        frames.append(frame)
    names=("hist","catboost","selected")
    boot={n:[paired_macro_bootstrap(frames,base="control",candidate=n,block_days=b) for b in (7,14,28)] for n in names}
    guards={n:[(fid,k) for fid,m in metrics.items() for k,v in m[n].items() if v["value"]/m["control"][k]["value"]>1.05] for n in names}
    screened={n:bool(b[0]["score"]<=.9975 and sum(s<1 for s in b[0]["fold_scores"])>=2 and b[0]["ci95"][1]<1 and not guards[n]) for n,b in boot.items()}
    result={"experiment_id":"E027R01","status":"completed","best":"selected","screened":screened,"bootstrap":boot,
            "guardrails":guards,"metrics":metrics,"selections":selections,"diagnostics":"Per-fold complete JSON and trial JSONL",
            "runtime_seconds":round(time.perf_counter()-tick,3),"spring_evaluated":False,"december_evaluated":False}
    save(OUT/"run_status.json",result);register(result)
    print("E027R01 completed",screened,flush=True)

if __name__=="__main__": main()
