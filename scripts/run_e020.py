"""Evaluate temporal and spatial event summaries against frequency controls."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = str(min(16, os.cpu_count() or 1))
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scipy import sparse
from src.availability import attach_fixed_result_availability
from src.canonical_matches import build_canonical_matches
from src.count_metrics import TARGETS, count_metrics
from src.event_inventory import lagged_profiles, summary_key
from src.event_spatiotemporal import VERSION, scan_spatiotemporal, scan_partitioned, match_blocks, lagged_numeric
from src.poisson_gbdt import default_gbdt_feature_columns, fit_poisson_gbdt_models, predict_poisson_gbdt_models
from src.research_diagnostics import paired_macro_bootstrap
from src.team_elo import build_team_elo
from src.team_ewma import build_team_ewma
from src.temporal_features import build_point_in_time_features

CONFIG=json.loads((ROOT/"configs/e020.json").read_text())
MODEL=json.loads((ROOT/CONFIG["model_config"]).read_text())["model"]
FOLDS=json.loads((ROOT/CONFIG["folds_config"]).read_text())["folds"]
OUT=ROOT/"experiments/results/E020"


def save(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


def cached(feed, available):
    cache=OUT/"cache"
    cache.mkdir(parents=True,exist_ok=True)
    path=ROOT/f"data/feed{feed}_events.parquet"
    key={**summary_key(path,available),"transform":VERSION,"spatial":feed==1}
    manifest=cache/f"feed{feed}.json"
    if manifest.exists():
        entry=json.loads(manifest.read_text())
        if entry["key"] != key:
            raise ValueError(f"Stale cache feed{feed}")
        mats=[sparse.load_npz(cache/f"feed{feed}_{i}.npz") for i in range(4)]
        scalars=np.load(cache/f"feed{feed}_scalars.npy")
        return mats,scalars,entry
    print("E020 scan feed",feed,flush=True)
    if feed == 1:
        mats,scalars,audit=scan_spatiotemporal(path,available,spatial=True)
    else:
        mats,scalars,audit=scan_partitioned(path,available,spatial=False,temp_dir=cache)
    for i,m in enumerate(mats):
        sparse.save_npz(cache/f"feed{feed}_{i}.npz",m)
    np.save(cache/f"feed{feed}_scalars.npy",scalars)
    entry={"key":key,"audit":audit}
    save(manifest,entry)
    return mats,scalars,entry


def register(r):
    path=ROOT/"experiments/experiment_log.csv"
    with path.open(newline="") as f:
        reader=csv.DictReader(f);fields,rows=reader.fieldnames,list(reader)
    if any(x["experiment_id"]=="E020" for x in rows):
        raise ValueError("E020 already registered")
    best=r["best"]
    row=dict.fromkeys(fields,"")
    row.update(experiment_id="E020",hypothesis_id="H17",status="completed" if any(r["screened"].values()) else "rejected",
        baseline_id="E019.feed_top20",data_version="EDA SHA256 verified E011; cache hashes E020",
        train_cutoff="fold-local availability",validation_folds="F1-F3",
        feature_set=f"E013 + frequency + temporal/spatial; best={best}",model="poisson_gbdt",
        hyperparameters="top20 frequency; 15-minute bins; top5 interaction codes; delay=3h; seed=42",seed="42",
        fit_policy="fold-local frozen GBDT; availability-gated histories",runtime_seconds=str(r["runtime_seconds"]),
        artifact="experiments/results/E020/run_status.json",notes="Neutral zones; no timestamp publication proof.")
    mapping={"mae_home_goals":"MAE_home_goals_90","mae_away_goals":"MAE_away_goals_90",
       "mae_home_corners":"MAE_home_corners_90","mae_away_corners":"MAE_away_corners_90",
       "poisson_dev_home_goals":"deviance_home_goals_90","poisson_dev_away_goals":"deviance_away_goals_90",
       "poisson_dev_home_corners":"deviance_home_corners_90","poisson_dev_away_corners":"deviance_away_corners_90",
       "mae_total_goals":"MAE_total_goals","mae_total_corners":"MAE_total_corners"}
    for col,metric in mapping.items():
        row[col]=str(sum(v[best][metric]["value"] for v in r["metrics"].values())/len(FOLDS))
    rows.append(row)
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    subprocess.run([sys.executable,"scripts/update_metrics_summary.py"],check=True)


def names_for(block,n,feed):
    return [f"feed{feed}_{block}_{i}" for i in range(n)]


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/"run_status.json").exists():
        raise FileExistsError("E020 already completed")
    started=time.perf_counter()
    filters=[("kickoff_utc","<",pd.Timestamp("2025-12-01"))]
    core=pd.read_parquet("data/core_matches.parquet",filters=filters)
    opened=pd.read_parquet("data/open_matches.parquet",filters=filters)
    available=attach_fixed_result_availability(build_canonical_matches(opened,core),delay_hours=3).reset_index(drop=True)
    del opened
    caches={}; manifests={}
    for feed in CONFIG["feeds"]:
        mats,scalars,entry=cached(feed,available)
        caches[feed]=(mats,scalars)
        manifests[str(feed)]=entry
    print("E020 building E013 features",flush=True)
    base=build_point_in_time_features(available).set_index("match_id")
    ewma=build_team_ewma(available,base,half_lives=(90,))[90]
    elo=build_team_elo(available)["elo_margin"]
    base=base.loc[:,default_gbdt_feature_columns()].join(ewma).join(elo)
    history=available.set_index("match_id")
    frames=[];metrics={};audit={}
    for fold in FOLDS:
        fid=fold["id"];start,end=pd.Timestamp(fold["start"]),pd.Timestamp(fold["end"])
        tr=np.flatnonzero(((available.kickoff_utc<start)&(available.availability_time<start)).to_numpy())
        ids=pd.Index(available.match_id.iloc[tr])
        truth=core.loc[(core.kickoff_utc>=start)&(core.kickoff_utc<end)].set_index("match_id").loc[:,list(TARGETS)]
        assert not ids.intersection(truth.index).size
        old=pd.read_parquet(ROOT/f"experiments/results/E013/{fid}.parquet")
        frame=truth.join(history.loc[truth.index,["kickoff_utc","league_id","season_id"]])
        control=old.loc[truth.index,[f"elo_margin__{t}" for t in TARGETS]].rename(columns={f"elo_margin__{t}":t for t in TARGETS})
        metrics[fid]={"control":count_metrics(truth,control)}
        for t in TARGETS: frame[f"control__{t}"]=control[t]
        audit[fid]={}
        saved = OUT/f"{fid}.parquet"
        saved_metrics = OUT/f"{fid}_metrics.json"
        if saved.exists() and saved_metrics.exists():
            restored = pd.read_parquet(saved)
            if not restored.loc[truth.index,list(TARGETS)].equals(truth):
                raise ValueError("Saved fold truth mismatch")
            metrics[fid] = json.loads(saved_metrics.read_text())
            for feed in CONFIG["feeds"]:
                _, scalars = caches[feed]
                audit[fid][str(feed)]={"train_covered":int((scalars[tr,0]>0).sum()),"train_n":len(tr),
                    "minute_valid":int(scalars[tr,1].sum()),"zone_events":int(scalars[tr,5].sum()),
                    "distinct_time_gaps":int(scalars[tr,2].sum()),"zone_pairs":int(scalars[tr,6].sum())}
            frames.append(restored)
            print("E020 reuse",fid,flush=True)
            continue
        for feed in CONFIG["feeds"]:
            mats,scalars=caches[feed]
            book=json.loads((ROOT/f"experiments/results/E019/feed{feed}_{fid}_codebook.json").read_text())
            codes=book["codes"][:20]
            oldfeed=pd.read_parquet(ROOT/f"experiments/results/E019/feed{feed}_{fid}.parquet")
            freq=oldfeed.loc[truth.index,[f"feed{feed}_top20__{t}" for t in TARGETS]].rename(
                columns={f"feed{feed}_top20__{t}":t for t in TARGETS})
            ref=f"freq{feed}"
            metrics[fid][ref]=count_metrics(truth,freq)
            for t in TARGETS: frame[f"{ref}__{t}"]=freq[t]
            audit[fid][str(feed)]={"train_covered":int((scalars[tr,0]>0).sum()),"train_n":len(tr),
                "minute_valid":int(scalars[tr,1].sum()),"zone_events":int(scalars[tr,5].sum()),
                "distinct_time_gaps":int(scalars[tr,2].sum()),"zone_pairs":int(scalars[tr,6].sum())}
            if codes:
                zone_counts=np.asarray(mats[2][tr].sum(axis=0)).ravel()
                zones=[int(z) for z in np.argsort(-zone_counts,kind="stable") if zone_counts[z]>0][:20]
                blocks=match_blocks(mats,scalars,codes,spatial=feed==1,zones=zones,interaction_codes=codes[:5])
                freq_features=lagged_profiles(available,sparse.load_npz(ROOT/f"experiments/results/E019/cache/feed{feed}.npz"),codes)
                lag={}
                for block,values in blocks.items():
                    lag[block]=lagged_numeric(available,values,names_for(block,values.shape[1],feed))
                del blocks
            else:
                freq_features=None;lag={}
            for variant in CONFIG["variants"][str(feed)]:
                name=f"feed{feed}_{variant}"
                if not codes:
                    pred=freq
                else:
                    selected={"time":["time"],"zone":["zone"],"time_zone":["time","zone"],
                              "interactions":["time","code_phase"]+(["zone","code_zone"] if feed==1 else [])}[variant]
                    features=base.join(freq_features)
                    for key in selected:
                        features=features.join(lag[key])
                    print("E020",fid,name,"columns",len(features.columns),flush=True)
                    models,cols=fit_poisson_gbdt_models(features.loc[ids].reset_index(),
                        history.loc[ids,list(TARGETS)],feature_columns=list(features.columns),**MODEL)
                    pred=predict_poisson_gbdt_models(models,features.loc[truth.index].reset_index(),
                        feature_columns=cols).loc[truth.index]
                    del features,models
                metrics[fid][name]=count_metrics(truth,pred)
                for t in TARGETS: frame[f"{name}__{t}"]=pred[t]
            del freq_features,lag
        frame.to_parquet(OUT/f"{fid}.parquet")
        frames.append(frame)
        save(OUT/f"{fid}_metrics.json",metrics[fid])
    names=[f"feed{f}_{v}" for f in CONFIG["feeds"] for v in CONFIG["variants"][str(f)]]
    boot={n:{ref:[paired_macro_bootstrap(frames,base=ref,candidate=n,block_days=d) for d in (7,14,28)]
             for ref in ("control",f"freq{n[4]}")} for n in names}
    guards={n:[(fid,k,ref,v["value"]/m[ref][k]["value"]) for fid,m in metrics.items()
               for k,v in m[n].items() for ref in ("control",f"freq{n[4]}")
               if v["value"]/m[ref][k]["value"]>1.05] for n in names}
    screened={n:bool(not guards[n] and all(b[0]["score"]<=.9975 and sum(s<1 for s in b[0]["fold_scores"])>=2
              and b[0]["ci95"][1]<1 for b in boot[n].values())) for n in names}
    best=min(names,key=lambda n:boot[n]["control"][0]["score"])
    result={"experiment_id":"E020","status":"completed","best":best,"screened":screened,
        "bootstrap":boot,"guardrails":guards,"metrics":metrics,"coverage":audit,"cache_manifests":manifests,
        "runtime_seconds":round(time.perf_counter()-started,3),"spring_evaluated":False,"december_evaluated":False}
    save(OUT/"run_status.json",result)
    register(result)
    print("E020 completed",best,screened,flush=True)


if __name__=="__main__":
    main()
