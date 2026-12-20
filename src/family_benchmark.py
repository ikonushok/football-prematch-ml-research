"""Time fixed Poisson estimators on identical, target-specific masks."""
from threading import Event, Thread
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.count_metrics import TARGETS
from src.learner_families import fit_family, predict_family


def benchmark(family, inputs, training, index):
    if not training.index.is_unique or len(training.index.intersection(index)):
        raise ValueError("Invalid training IDs")
    proc = psutil.Process()
    stop = Event()
    samples = [proc.memory_info().rss]

    def monitor():
        while not stop.wait(.05):
            samples.append(proc.memory_info().rss)

    thread = Thread(target=monitor, daemon=True)
    thread.start()
    pred = pd.DataFrame(index=index)
    fit = predict = 0.
    try:
        for t in TARGETS:
            start = perf_counter()
            data = inputs["goals" if "goals" in t else "corners"]
            y = training[t].dropna()
            imp = SimpleImputer(strategy="median")
            x = imp.fit_transform(data.loc[y.index])
            if family == "poisson_glm":
                scaler = StandardScaler()
                x = scaler.fit_transform(x)
            model = fit_family(family, x, y)
            fit += perf_counter() - start
            start = perf_counter()
            v = imp.transform(data.loc[index])
            if family == "poisson_glm":
                v = scaler.transform(v)
            pred[t] = predict_family(model, v)
            predict += perf_counter() - start
            del model, x, v
    finally:
        stop.set()
        thread.join()
    return pred, dict(fit_s=fit, predict_s=predict, peak_rss_mib=max(samples)/2**20,
                      start_rss_mib=samples[0]/2**20)
