"""Evaluate conservative event sequences and train-only style compression."""
import csv,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]=str(min(16,os.cpu_count() or 1))
os.chdir(ROOT);sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from src.availability import attach_fixed_result_availability
from src.canonical_matches import build_canonical_matches
from src.count_metrics import TARGETS,count_metrics
from src.event_inventory import summary_key,lagged_profiles
from src.event_sequences import VERSION,scan_sequences,select_ngrams,sequence_values,take_codes
from src.event_spatiotemporal import match_blocks,lagged_numeric
from src.poisson_gbdt import default_gbdt_feature_columns,fit_poisson_gbdt_models,predict_poisson_gbdt_models
from src.research_diagnostics import paired_macro_bootstrap
from src.team_elo import build_team_elo
from src.team_ewma import build_team_ewma
from src.temporal_features import build_point_in_time_features

CFG=json.loads((ROOT/"configs/e021.json").read_text())
MODEL=json.loads((ROOT/CFG["model_config"]).read_text())["model"]
FOLDS=json.loads((ROOT/CFG["folds_config"]).read_text())["folds"]
OUT=ROOT/"experiments/results/E021"


def save(p,x): p.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n")


def cache_feed(feed,d):
    cache=OUT/"cache";cache.mkdir(parents=True,exist_ok=True)
    path=ROOT/f"data/feed{feed}_events.parquet"
    key={**summary_key(path,d),"sequence_version":VERSION}
    manifest=cache/f"feed{feed}.json"
    if manifest.exists():
        entry=json.loads(manifest.read_text())
        if entry["key"]!=key: raise ValueError("Stale cache")
        mats=[sparse.load_npz(cache/f"feed{feed}_{i}.npz") for i in range(3)]
        return mats,np.load(cache/f"feed{feed}_scalar.npy"),entry
    print("E021 scan",feed,flush=True)
    mats,scalar=scan_sequences(path,d,cache)
    for i,m in enumerate(mats): sparse.save_npz(cache/f"feed{feed}_{i}.npz",m)
    np.save(cache/f"feed{feed}_scalar.npy",scalar)
    entry={"key":key};save(manifest,entry)
    return mats,scalar,entry


def register(r):
    p=ROOT/"experiments/experiment_log.csv"
    with p.open(newline="") as f:
        reader=csv.DictReader(f);fields,rows=reader.fieldnames,list(reader)
    if any(x["experiment_id"]=="E021" for x in rows): raise ValueError("Already registered")
    row=dict.fromkeys(fields,"")
    row.update(experiment_id="E021",hypothesis_id="H17",status="completed" if any(r["screened"].values()) else "rejected",
        baseline_id="E020.feed_time",data_version="EDA SHA256 verified E011; cache hashes E021",
        train_cutoff="fold-local availability",validation_folds="F1-F3",
        feature_set="E013 + frequency/time + sequences; best="+r["best"],model="poisson_gbdt",
        hyperparameters="support=100; top30; SVD8; seed=42; delay=3h",seed="42",
        fit_policy="fold-local vocab and SVD; frozen GBDT",runtime_seconds=str(r["runtime_seconds"]),
        artifact="experiments/results/E021/run_status.json",notes="Conservative order; unverified publication time.")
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
    start_time=time.perf_counter()
    filt=[("kickoff_utc","<",pd.Timestamp("2025-12-01"))]
    core=pd.read_parquet("data/core_matches.parquet",filters=filt)
    opened=pd.read_parquet("data/open_matches.parquet",filters=filt)
    d=attach_fixed_result_availability(build_canonical_matches(opened,core),delay_hours=3).reset_index(drop=True)
    del opened
    base_path=OUT/"cache"/"base.parquet"
    base_path.parent.mkdir(parents=True,exist_ok=True)
    if base_path.exists():
        base=pd.read_parquet(base_path)
        if set(base.index)!=set(d.match_id):
            raise ValueError("Base cache ID mismatch")
        print("E021 reuse base",flush=True)
    else:
        print("E021 building base",flush=True)
        base=build_point_in_time_features(d).set_index("match_id")
        ewma=build_team_ewma(d,base,half_lives=(90,))[90]
        elo=build_team_elo(d)["elo_margin"]
        base=base.loc[:,default_gbdt_feature_columns()].join(ewma).join(elo)
        base.to_parquet(base_path)
    history=d.set_index("match_id")
    frames={f["id"]:{} for f in FOLDS};metrics={f["id"]:{} for f in FOLDS};audit={};manifests={}
    for feed in CFG["feeds"]:
        mats,scalar,manifest=cache_feed(feed,d);manifests[str(feed)]=manifest
        freqmat=sparse.load_npz(ROOT/f"experiments/results/E019/cache/feed{feed}.npz")
        audit[str(feed)]={}
        for fold in FOLDS:
            fid=fold["id"];start,end=pd.Timestamp(fold["start"]),pd.Timestamp(fold["end"])
            tr=np.flatnonzero(((d.kickoff_utc<start)&(d.availability_time<start)).to_numpy())
            ids=pd.Index(d.match_id.iloc[tr])
            truth=core.loc[(core.kickoff_utc>=start)&(core.kickoff_utc<end)].set_index("match_id").loc[:,list(TARGETS)]
            assert not ids.intersection(truth.index).size
            book=json.loads((ROOT/f"experiments/results/E019/feed{feed}_{fid}_codebook.json").read_text())
            codes=book["codes"][:20]
            old=pd.read_parquet(ROOT/f"experiments/results/E020/{fid}.parquet")
            ref=old.loc[truth.index,[f"feed{feed}_time__{t}" for t in TARGETS]].rename(
                columns={f"feed{feed}_time__{t}":t for t in TARGETS})
            control=old.loc[truth.index,[f"control__{t}" for t in TARGETS]].rename(columns={f"control__{t}":t for t in TARGETS})
            frame=truth.join(history.loc[truth.index,["kickoff_utc","league_id"]])
            for t in TARGETS:
                frame[f"control__{t}"]=control[t];frame[f"ref{feed}__{t}"]=ref[t]
            metrics[fid]["control"]=count_metrics(truth,control)
            metrics[fid][f"ref{feed}"]=count_metrics(truth,ref)
            selected=[select_ngrams(m,tr,CFG["max_ngrams"],CFG["support"]) for m in mats]
            audit[str(feed)][fid]={"train_n":len(tr),"events":int(scalar[tr,0].sum()),
                "ordered_pairs":int(scalar[tr,1].sum()),"seq_events":int(scalar[tr,5].sum()),
                "ambiguous_events":int(scalar[tr,6].sum()),"selected":[x.tolist() for x in selected]}
            checkpoint=OUT/f"feed{feed}_{fid}.complete"
            saved=OUT/f"feed{feed}_{fid}.parquet"
            if checkpoint.exists() and saved.exists():
                frame=pd.read_parquet(saved)
                if not frame.loc[truth.index,list(TARGETS)].equals(truth):
                    raise ValueError("Checkpoint truth mismatch")
                for variant in CFG["variants"]:
                    name=f"feed{feed}_{variant}"
                    pred=frame[[f"{name}__{t}" for t in TARGETS]].rename(
                        columns={f"{name}__{t}":t for t in TARGETS})
                    metrics[fid][name]=count_metrics(truth,pred)
                frames[fid][feed]=frame
                print("E021 reuse",feed,fid,flush=True)
                continue
            if codes:
                freq=lagged_profiles(d,freqmat,codes)
                blocks=match_blocks(sparse.load_npz(ROOT/f"experiments/results/E020/cache/feed{feed}_0.npz"),
                    scalar,[],spatial=False) if False else None
                # E020 timing summaries use the same event-time gate and literal minute bins.
                from src.event_spatiotemporal import match_blocks as time_blocks
                c20=ROOT/f"experiments/results/E020/cache/feed{feed}"
                tm=[sparse.load_npz(str(c20)+f"_{i}.npz") for i in range(4)]
                ts=np.load(str(c20)+"_scalars.npy")
                tb=time_blocks(tm,ts,[],spatial=False)["time"]
                timed=lagged_numeric(d,tb,[f"f{feed}_time_{i}" for i in range(tb.shape[1])])
                del tm,ts,tb
                raw=sequence_values(mats,scalar,selected)
                # Compression is fitted only on this fold's training rows.
                sparse_parts=[take_codes(mats[i],selected[i]) for i in (0,1) if len(selected[i])]
                if sparse_parts:
                    x=sparse.hstack(sparse_parts,format="csr").astype(np.float32)
                    denom=np.maximum(scalar[:,1],1)
                    x=x.multiply(1/denom[:,None]).tocsr()
                    k=min(CFG["svd_components"],x.shape[1]-1,len(tr)-1)
                    if k>0:
                        svd=TruncatedSVD(n_components=k,random_state=42)
                        svd.fit(x[tr]);raw["svd"]=svd.transform(x).astype(np.float32)
                        audit[str(feed)][fid]["svd_variance"]=float(svd.explained_variance_ratio_.sum())
                    del x
                lag={k:lagged_numeric(d,v,[f"f{feed}_{k}_{i}" for i in range(v.shape[1])]) for k,v in raw.items()}
                del raw
            for variant in CFG["variants"]:
                name=f"feed{feed}_{variant}"
                key={"bigrams":"bigram","trigrams":"trigram"}.get(variant,variant)
                if not codes or key not in lag:
                    pred=ref
                else:
                    features=base.join(freq).join(timed).join(lag[key])
                    print("E021",fid,name,len(features.columns),flush=True)
                    models,cols=fit_poisson_gbdt_models(features.loc[ids].reset_index(),
                        history.loc[ids,list(TARGETS)],feature_columns=list(features.columns),**MODEL)
                    pred=predict_poisson_gbdt_models(models,features.loc[truth.index].reset_index(),feature_columns=cols).loc[truth.index]
                    del features,models
                metrics[fid][name]=count_metrics(truth,pred)
                for t in TARGETS: frame[f"{name}__{t}"]=pred[t]
            frame.to_parquet(OUT/f"feed{feed}_{fid}.parquet")
            checkpoint.write_text("completed corrected variants\n")
            frames[fid][feed]=frame
            if codes: del freq,timed,lag
        del mats,scalar,freqmat
    merged=[]
    for fold in FOLDS:
        parts=frames[fold["id"]];frame=parts[1].copy()
        for feed in (2,3):
            frame=frame.join(parts[feed][[c for c in parts[feed] if c.startswith(f"feed{feed}_") or c.startswith(f"ref{feed}__")]])
        merged.append(frame)
    names=[f"feed{f}_{v}" for f in CFG["feeds"] for v in CFG["variants"]]
    boot={n:{ref:[paired_macro_bootstrap(merged,base=ref,candidate=n,block_days=b) for b in (7,14,28)]
             for ref in ("control",f"ref{n[4]}")} for n in names}
    guards={n:[(fid,k,ref) for fid,m in metrics.items() for k,v in m[n].items()
               for ref in ("control",f"ref{n[4]}") if v["value"]/m[ref][k]["value"]>1.05] for n in names}
    screened={n:bool(not guards[n] and all(b[0]["score"]<=.9975 and sum(s<1 for s in b[0]["fold_scores"])>=2
              and b[0]["ci95"][1]<1 for b in boot[n].values())) for n in names}
    best=min(names,key=lambda n:boot[n]["control"][0]["score"])
    r={"experiment_id":"E021","status":"completed","best":best,"screened":screened,"bootstrap":boot,
       "guardrails":guards,"metrics":metrics,"audit":audit,"manifests":manifests,
       "runtime_seconds":round(time.perf_counter()-start_time,3),"spring_evaluated":False,"december_evaluated":False}
    save(OUT/"run_status.json",r);register(r)
    print("E021 completed",best,screened,flush=True)


if __name__=="__main__": main()
