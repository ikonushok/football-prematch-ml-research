"""Offline R11C pipeline. No experiment artifacts or external services."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.alternative_ratings import ratings
from src.availability import attach_fixed_result_availability
from src.canonical_matches import build_canonical_matches
from src.combined_blocks import blocks, design
from src.count_metrics import TARGETS
from src.event_inventory import MAX_CODES, lagged_profiles, support
from src.event_spatiotemporal import lagged_numeric
from src.final_history import build_base
from src.goal_quality import goal_blocks
from src.learner_families import fit_family, predict_family

OUTPUT = ["match_id", *[t.removesuffix("_90") for t in TARGETS]]


def read_config(root,name):
    return json.loads((root/"configs"/(name+".json")).read_text())


def validate_output(frame, ids):
    if list(frame)!=OUTPUT or not frame.match_id.is_unique or frame.match_id.isna().any():
        raise ValueError("Invalid prediction schema or duplicate ID")
    if not frame.match_id.reset_index(drop=True).equals(ids.reset_index(drop=True)):
        raise ValueError("ID order, coverage or dtype mismatch")
    p=frame[OUTPUT[1:]].to_numpy(float)
    if not np.isfinite(p).all() or (p<0).any():
        raise ValueError("Invalid predictions")


def write_predictions(frame,ids,path):
    validate_output(frame,ids)
    tmp=path.with_suffix(".tmp")
    try:
        frame.to_parquet(tmp,index=False)
        validate_output(pd.read_parquet(tmp),ids)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def event_matrix(paths,d):
    # R11B sums the three sides. Store the aggregate in one slot per code.
    ids=pd.Index(d.match_id)
    release=pd.to_datetime(d.availability_time,utc=True).to_numpy(dtype="datetime64[ns]")
    shape=(len(d),3*MAX_CODES)
    parts=[]
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1000000,
                columns=["match_id","event","event_time"]):
            rows=ids.get_indexer(batch.column("match_id").to_numpy(zero_copy_only=False))
            stamp=batch.column("event_time").to_numpy(zero_copy_only=False).astype("datetime64[ns]")
            ix=np.flatnonzero((rows>=0)&(stamp<release[rows]))
            if not len(ix):
                continue
            labels,unique=pd.factorize(batch.column("event").take(ix).to_pandas())
            lookup=np.full(len(unique)+1,-1,dtype=int)
            for j,v in enumerate(unique):
                m=re.fullmatch(r"event(\d+)",str(v))
                if m and int(m[1])<MAX_CODES:
                    lookup[j]=int(m[1])
            codes=lookup[labels]
            ok=codes>=0
            keys,n=np.unique(rows[ix[ok]]*MAX_CODES+codes[ok],return_counts=True)
            parts.append(sparse.csr_matrix((n,(keys//MAX_CODES,3*(keys%MAX_CODES))),shape=shape))
    if not parts:
        return sparse.csr_matrix(shape,dtype=np.int64)
    while len(parts)>1:
        parts=[parts[i]+parts[i+1] for i in range(0,len(parts)-1,2)]+(parts[-1:] if len(parts)%2 else [])
    return parts[0]


def frequencies(matrix,d,train):
    counts=support(matrix,np.flatnonzero(train))
    order=np.lexsort((np.arange(len(counts)),-counts))
    codes=order[counts[order]>0][:20]
    coverage=lagged_numeric(d,(matrix.sum(axis=1).A1>0)[:,None],["feed1_coverage"])
    return coverage.join(lagged_profiles(d,matrix,codes)) if len(codes) else coverage


def solve(root, *, replay=False, reserve=False):
    root=Path(root)
    cfg=read_config(root,"final")
    window=read_config(root,"e030") if replay else cfg
    start=pd.Timestamp(window["start"] if replay else window["cutoff"])
    end=pd.Timestamp(window["end"])
    data=root/"data"
    folders=[data] if replay else [data,data/"spring"]
    def read(name):
        frames=[]
        for folder in folders:
            path=folder/(name+".parquet")
            if not path.exists():
                raise FileNotFoundError(f"Required employer input: {path}")
            filters=[("kickoff_utc","<",end if replay or folder!=data else start)]
            if folder!=data:
                filters.append(("kickoff_utc",">=",start))
            frames.append(pd.read_parquet(path,filters=filters))
        return pd.concat(frames,ignore_index=True)
    core=read("core_matches")
    ids=core.loc[core.kickoff_utc>=start,"match_id"].reset_index(drop=True)
    if ids.empty:
        raise ValueError("No evaluation matches")
    d=attach_fixed_result_availability(build_canonical_matches(read("open_matches"),core),
                                       delay_hours=cfg["delay_hours"]).reset_index(drop=True)
    train=d.availability_time<start
    h=d.set_index("match_id")
    print("Base history",len(d),"matches,",len(ids),"forecasts",flush=True)
    base=build_base(d)
    if reserve:
        common=goals=base
    else:
        print("Feed1 frequencies",flush=True)
        paths=[f/"feed1_events.parquet" for f in folders]
        fields=read_config(root,"e016")
        for field in fields["fields"]:
            for side in ("h","a"):
                if field+"_"+side not in d:
                    d[field+"_"+side]=np.nan
        events=frequencies(event_matrix([p for p in paths if p.exists()],d),d,train)
        print("Ratings and statistics",flush=True)
        extra,_=ratings(d)
        groups=blocks(d,base,fields,read_config(root,"e015")["variants"]["step08_half180"])
        common=design(groups,"BPSDC").join(list(extra.values())).join(events)
        quality,adjust=goal_blocks(d,groups["S"])
        goals=common.join(quality).join(adjust)
        if not replay and not paths[-1].exists():
            common.loc[ids,events.columns]=np.nan
            goals.loc[ids,events.columns]=np.nan
    return predict(root,h,start,ids,common,goals,cfg,reserve)


def predict(root,h,start,ids,common,goals,cfg,reserve=False,components=False):
    predictions={}
    model=read_config(root,"e011_protocol")["model"]
    out=ids.to_frame()
    for t in TARGETS:
        print("Fit",t,flush=True)
        data_x=goals if "goals" in t else common
        y=h.loc[h.availability_time<start,t].dropna()
        imp=SimpleImputer(strategy="median")
        x=imp.fit_transform(data_x.loc[y.index])
        v=imp.transform(data_x.loc[ids])
        weights={"hist":1.} if reserve else cfg["weights"][t]
        if min(weights.values())<0 or not np.isclose(sum(weights.values()),1):
            raise ValueError("Invalid weights")
        pred=np.zeros(len(ids))
        for name,w in weights.items():
            if name=="median":
                estimator=HistGradientBoostingRegressor(loss="absolute_error",early_stopping=False,**model)
                p=np.maximum(estimator.fit(x,y).predict(v),1e-6)
            elif name=="poisson_glm":
                scale=StandardScaler()
                fitted=fit_family(name,scale.fit_transform(x),y)
                p=predict_family(fitted,scale.transform(v))
            else:
                p=predict_family(fit_family(name,x,y),v)
            if components:
                predictions.setdefault(name,pd.DataFrame(index=pd.Index(ids)))[t]=p
            pred+=w*p
        out[t.removesuffix("_90")]=pred
        del x,v
    if components:
        return predictions
    validate_output(out,ids)
    return out,ids
