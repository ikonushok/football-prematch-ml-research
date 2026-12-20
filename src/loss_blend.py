"""Chronological comparison of mean and median count forecasts."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from src.count_metrics import TARGETS, count_metrics


def forecast(inputs, history, cutoff, index, model, loss):
    pred = pd.DataFrame(index=index)
    for t in TARGETS:
        x = inputs["goals" if "goals" in t else "corners"]
        y = history.loc[history.availability_time < cutoff, t].dropna()
        if len(y.index.intersection(index)):
            raise ValueError("Overlapping forecast and training rows")
        pipe = make_pipeline(SimpleImputer(strategy="median"),
            HistGradientBoostingRegressor(loss=loss, early_stopping=False, **model))
        pipe.fit(x.loc[y.index], y.to_numpy(dtype=float))
        pred[t] = np.maximum(1e-6, pipe.predict(x.loc[index]))
    if not np.isfinite(pred.to_numpy()).all():
        raise ValueError("Invalid forecast")
    return pred


def mix(mean, median, weights):
    if not mean.index.equals(median.index):
        raise ValueError("Forecast order mismatch")
    out = mean.copy()
    for family, w in weights.items():
        if not 0 <= w <= 1:
            raise ValueError("Invalid weight")
        for t in TARGETS:
            if family in t:
                out[t] = (1-w)*mean[t] + w*median[t]
    return out


def select_weights(truth, mean, median, grid):
    ref = count_metrics(truth, mean)
    losses = {"goals": {}, "corners": {}}
    for w in grid:
        m = count_metrics(truth, mix(mean, median, dict.fromkeys(losses, w)))
        for family, scores in losses.items():
            scores[w] = float(np.mean([m[k]["value"]/ref[k]["value"] for k in ref if family in k]))
    return {f:min(s, key=lambda w:(s[w],w)) for f,s in losses.items()}, losses
