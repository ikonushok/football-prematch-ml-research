"""Simplex stacking of fixed, previously released forecasts."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from src.count_metrics import TARGETS
from src.residual_ensemble import fit_residual, predict_residual


def weights(y, x):
    mask = np.isfinite(y)
    y, x = np.asarray(y)[mask], x[mask]
    if not len(y) or not np.isfinite(x).all() or (x <= 0).any():
        raise ValueError("Invalid OOF values")
    w0 = np.full(x.shape[1], 1/x.shape[1])
    if len(w0) == 1:
        return w0
    base = x @ w0
    mae = max(np.abs(base-y).mean(), 1e-8)
    dev = max(2*np.mean(base-y+y*np.log(np.maximum(y,1)/base)), 1e-8)
    def objective(w):
        mu = x @ w
        delta = w-w0
        value = .5*np.abs(mu-y).mean()/mae + np.mean(mu-y*np.log(mu))/dev + .01*(delta@delta)
        grad = x.T @ (.5*np.sign(mu-y)/mae+(1-y/mu)/dev)/len(y)+.02*delta
        return value,grad
    fit = minimize(objective,w0,jac=True,method="SLSQP",bounds=[(0,1)]*len(w0),
                   constraints={"type":"eq","fun":lambda w:w.sum()-1},options={"ftol":1e-10,"maxiter":300})
    if not fit.success:
        raise ValueError(fit.message)
    w = np.maximum(fit.x,0)
    return w/w.sum()


def stack(y,train,test):
    index=next(iter(test.values())).index
    if set(train)!=set(test) or len(index.intersection(y.index)):
        raise ValueError("Invalid split")
    if any(not train[n].index.equals(y.index) or not test[n].index.equals(index) for n in train):
        raise ValueError("Forecast index mismatch")
    out={n:pd.DataFrame(index=index) for n in ["uniform","weighted",*["without_"+k for k in train]]}
    inner=pd.DataFrame(index=y.index)
    audit={}
    for t in TARGETS:
        a=pd.DataFrame({n:p[t] for n,p in train.items()})
        b=pd.DataFrame({n:p[t] for n,p in test.items()})
        names=list(a.columns[~a.T.duplicated()])
        if len(names)<2:
            raise ValueError("Too few distinct components")
        a,b=a[names],b[names]
        np.testing.assert_array_equal(b.to_numpy()@np.eye(len(names)),b.to_numpy())
        inner[t]=a.mean(axis=1)
        out["uniform"][t]=b.mean(axis=1)
        record=audit[t]={"names":names,"weights":{}}
        for drop in [None,*train]:
            cols=[n for n in names if n!=drop]
            w=weights(y[t].to_numpy(float),a[cols].to_numpy())
            label="weighted" if drop is None else "without_"+drop
            out[label][t]=b[cols].to_numpy()@w
            record["weights"][label]=dict(zip(cols,w.tolist()))
    models=fit_residual(pd.DataFrame(index=y.index),y,inner)
    out["residual"]=predict_residual(models,pd.DataFrame(index=index),out["uniform"])
    return out,audit
