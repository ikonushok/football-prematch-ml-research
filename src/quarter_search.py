"""Frozen-quarter search, with monthly scores and strict availability."""
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from src.count_metrics import TARGETS, count_metrics
from src.temporal_hpo import metric_ratio, inner_windows


def inner_ids(h, cutoff):
    return [h.index[h.is_core_match & (h.kickoff_utc >= a) & (h.kickoff_utc < b)
                    & (h.availability_time < cutoff)] for a,b in inner_windows(cutoff)]


def fit_grid(inputs,h,start,index,cfg,deadline,chosen=None,seed=42):
    train=h.loc[h.availability_time < start]
    if len(train.index.intersection(index)):
        raise ValueError("Training overlap")
    result={}
    def record(name,t,p):
        if not np.isfinite(p).all() or (p<=0).any():
            raise ValueError("Invalid forecast")
        if name not in result:
            result[name]=pd.DataFrame(index=index)
        result[name][t]=p
    for t in TARGETS:
        print(start.date(),seed,t,round(time.process_time()),flush=True)
        data=inputs["goals" if "goals" in t else "corners"]
        y=train[t].dropna()
        imp=SimpleImputer(strategy="median")
        x=imp.fit_transform(data.loc[y.index])
        v=imp.transform(data.loc[index])
        for i,(leaves,minimum,l2) in enumerate(cfg["hist"]):
            steps=[k for k in cfg["iterations"] if not chosen or chosen["hist"]==f"hist_{i}_{k}"]
            if not steps:
                continue
            if time.process_time()>=deadline:
                raise TimeoutError("CPU limit")
            model=HistGradientBoostingRegressor(loss="poisson",max_iter=max(steps),
                learning_rate=cfg["learning_rate"],max_leaf_nodes=leaves,min_samples_leaf=minimum,
                l2_regularization=l2,early_stopping=False,random_state=seed)
            model.fit(x,y)
            for k,p in enumerate(model.staged_predict(v),1):
                if k in steps:
                    record(f"hist_{i}_{k}",t,p)
            del model
        scaler=StandardScaler()
        x=scaler.fit_transform(x)
        v=scaler.transform(v)
        for i,ridge in enumerate(cfg["glm"]):
            if chosen and chosen["glm"]!=f"glm_{i}":
                continue
            if time.process_time()>=deadline:
                raise TimeoutError("CPU limit")
            glm=PoissonRegressor(alpha=ridge,solver="newton-cholesky",max_iter=100,tol=1e-7)
            glm.fit(x,y)
            record(f"glm_{i}",t,glm.predict(v))
    return result


def select(predictions,truth,months):
    scores={n:[] for n in predictions}
    for ids in months:
        metrics={n:count_metrics(truth.loc[ids],p.loc[ids]) for n,p in predictions.items()}
        for n,m in metrics.items():
            scores[n].append(metric_ratio(m,metrics["hist_0_120"]))
    chosen={kind:min((n for n in scores if n.startswith(kind+"_")),
                     key=lambda n:np.mean(scores[n])) for kind in ("hist","glm")}
    return chosen,scores
