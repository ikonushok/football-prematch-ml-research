"""Chronological, bounded hyperparameter search utilities."""
import numpy as np
import pandas as pd
from src.count_metrics import TARGETS,count_metrics


def inner_windows(cutoff):
    end=pd.Timestamp(cutoff)
    if end.day != 1:
        raise ValueError("Month boundary required")
    return [(end-pd.DateOffset(months=i),end-pd.DateOffset(months=i-1)) for i in (3,2,1)]


def metric_ratio(metrics, reference):
    if set(metrics)!=set(reference):
        raise ValueError("Metric sets differ")
    for k in metrics:
        if metrics[k]["ids_sha256"]!=reference[k]["ids_sha256"]:
            raise ValueError("Metric masks differ")
    return float(np.mean([metrics[k]["value"]/reference[k]["value"] for k in metrics]))


def fit_hpo_family(family, params, x, y, v, seed=42):
    if family=="hist":
        from sklearn.ensemble import HistGradientBoostingRegressor
        model=HistGradientBoostingRegressor(loss="poisson",early_stopping=False,random_state=seed,**params)
    elif family=="catboost":
        from catboost import CatBoostRegressor
        model=CatBoostRegressor(loss_function="Poisson",bootstrap_type="Bernoulli",
            thread_count=4,verbose=False,allow_writing_files=False,random_seed=seed,**params)
    else:
        raise ValueError(family)
    model.fit(x,y)
    p=model.predict(v,prediction_type="Exponent") if family=="catboost" else model.predict(v)
    p=np.asarray(p,dtype=float)
    if not np.isfinite(p).all() or (p<0).any():
        raise ValueError("Invalid prediction")
    return p


def fit_four(family,params,x,y,v,*,seed=42):
    result=pd.DataFrame(index=v.index,columns=list(TARGETS),dtype=float)
    xx=x.to_numpy();vv=v.to_numpy()
    for t in TARGETS:
        values=y[t].to_numpy(dtype=float);ok=np.isfinite(values)
        result[t]=fit_hpo_family(family,params,xx[ok],values[ok],vv,seed)
    return result
