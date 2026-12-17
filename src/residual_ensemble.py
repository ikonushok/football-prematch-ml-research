"""Chronological OOF ensemble weights and multiplicative count corrections."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from src.count_metrics import TARGETS


def fit_weights(y, predictions, penalty=.01):
    """Fit simplex weights on paired OOF counts for one target."""
    y=np.asarray(y,dtype=float);p=np.asarray(predictions,dtype=float)
    if p.ndim!=2 or len(y)!=len(p) or not np.isfinite(p).all() or (p<=0).any():
        raise ValueError("Positive aligned predictions required")
    ok=np.isfinite(y)
    y,p=y[ok],p[ok]
    if not len(y) or (y<0).any():
        raise ValueError("Observed nonnegative counts required")
    n=p.shape[1];uniform=np.full(n,1/n)
    # Scale the loss by the uniform ensemble's mean Poisson deviance.
    u=p @ uniform
    term=np.zeros(len(y));positive=y>0
    term[positive]=y[positive]*np.log(y[positive]/u[positive])
    scale=max(float(2*np.mean(term-y+u)),1e-8)
    def objective(w):
        mu=p @ w
        loss=2*np.mean(mu-y*np.log(mu))/scale+penalty*np.sum((w-uniform)**2)
        grad=2*(p.T @ (1-y/mu))/len(y)/scale+2*penalty*(w-uniform)
        return float(loss),grad
    result=minimize(objective,uniform,jac=True,method="SLSQP",bounds=[(0,1)]*n,
                    constraints={"type":"eq","fun":lambda w:w.sum()-1,
                                 "jac":lambda w:np.ones(n)},
                    options={"ftol":1e-11,"maxiter":200})
    if not result.success: raise RuntimeError(f"Ensemble weights: {result.message}")
    w=np.maximum(result.x,0)
    return w/w.sum()


def ensemble_predictions(truth, train_components, test_components, names):
    """Return uniform, fitted, and leave-one-out ensembles, per target."""
    index=next(iter(test_components.values())).index
    output={n:pd.DataFrame(index=index,columns=list(TARGETS),dtype=float)
            for n in ("uniform","weighted",*[f"without_{n}" for n in names])}
    weights={}
    for t in TARGETS:
        train=np.column_stack([train_components[n][t].to_numpy() for n in names])
        test=np.column_stack([test_components[n][t].to_numpy() for n in names])
        weights[t]={}
        for label,idx in [("weighted",list(range(len(names)))),
                          *[(f"without_{n}",[j for j in range(len(names)) if j!=i]) for i,n in enumerate(names)]]:
            w=fit_weights(truth[t],train[:,idx])
            output[label][t]=test[:,idx] @ w
            weights[t][label]={names[i]:float(v) for i,v in zip(idx,w)}
        output["uniform"][t]=test.mean(axis=1)
    return output,weights


def residual_features(base, mu):
    x=base.copy()
    x.columns=x.columns.astype(str)
    for t in TARGETS: x[f"offset_{t}"]=np.log(np.maximum(mu[t],1e-8))
    return x


def fit_residual(base, y, mu):
    """Fit multiplicative corrections using OOF means and Poisson weights."""
    x=residual_features(base,mu)
    models={}
    for t in TARGETS:
        ok=y[t].notna()
        m=mu.loc[ok,t].to_numpy()
        if (m<=0).any(): raise ValueError("Positive offsets required")
        model=HistGradientBoostingRegressor(loss="poisson",learning_rate=.05,max_iter=60,
            max_leaf_nodes=7,min_samples_leaf=200,l2_regularization=5.,early_stopping=False,random_state=42)
        model.fit(x.loc[ok],y.loc[ok,t].to_numpy()/m,sample_weight=m)
        models[t]=model
    return models


def predict_residual(models,base,mu):
    x=residual_features(base,mu)
    return pd.DataFrame({t:mu[t].to_numpy()*models[t].predict(x) for t in TARGETS},index=mu.index)


def residual_correlations(y,components):
    result={}
    for t in TARGETS:
        ok=y[t].notna()
        errors=pd.DataFrame({n:y.loc[ok,t]-p.loc[ok,t] for n,p in components.items()})
        result[t]=errors.corr().fillna(0).to_dict()
    return result
