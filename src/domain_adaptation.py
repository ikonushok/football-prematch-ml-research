"""Training-only population diagnostics and core/open adaptation."""
import numpy as np
import pandas as pd
from src.count_metrics import TARGETS


def core_fraction_weights(train, *, shrinkage=50., lower=.25, upper=4.):
    """Estimate smoothed core/open density ratios per league and season.

    Each target uses only rows with observed labels. Coverage strata are
    derived from training-label availability within each league-season.
    """
    if shrinkage <= 0 or not 0 < lower <= 1 <= upper:
        raise ValueError("Invalid weight parameters")
    result, audit = {}, {}
    for target in TARGETS:
        d = train.loc[train[target].notna(), ["league_id", "season_id", "is_core_match", target]].copy()
        if d.empty or not d.is_core_match.any():
            raise ValueError(f"No core labels for {target}")
        keys = ["league_id", "season_id"]
        # Coverage uses all training rows, including missing target labels.
        coverage = train.groupby(keys, dropna=False)[target].apply(lambda s: s.notna().mean())
        idx = pd.MultiIndex.from_frame(d[keys])
        cov = coverage.reindex(idx).to_numpy()
        d["coverage"] = pd.cut(cov, [-1, .5, .8, 1.01], labels=[0, 1, 2]).astype(float)
        groups = [*keys, "coverage"]
        stats = d.groupby(groups, dropna=False, observed=True).is_core_match.agg(["sum", "count"])
        global_rate = float(d.is_core_match.mean())
        rates = (stats["sum"] + shrinkage * global_rate) / (stats["count"] + shrinkage)
        row_rates = rates.reindex(pd.MultiIndex.from_frame(d[groups])).to_numpy()
        w = np.clip(row_rates / global_rate, lower, upper)
        w /= w.mean()
        result[target] = pd.Series(w, index=d.index)
        audit[target] = {"n": len(w), "core_n": int(d.is_core_match.sum()),
                         "mean": float(w.mean()), "min": float(w.min()), "max": float(w.max()),
                         "ess": float(w.sum()**2 / np.square(w).sum())}
    return result, audit


def stable_sample(ids, fraction, seed=42):
    """Deterministic nested subsamples using IDs, independent of targets."""
    if not 0 < fraction <= 1:
        raise ValueError("Invalid fraction")
    index = pd.Index(ids)
    hashes = pd.util.hash_pandas_object(pd.Series(index.to_numpy()), index=False).to_numpy(dtype="uint64")
    hashes ^= np.uint64(seed)
    # SplitMix64 disperses adjacent hashes before thresholding.
    with np.errstate(over="ignore"):
        hashes = (hashes ^ (hashes >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
        hashes = (hashes ^ (hashes >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
        hashes ^= hashes >> np.uint64(31)
    return index if fraction == 1 else index[hashes / float(2**64) < fraction]


def pooling_weights(train_core, evaluation, *, strength=500.):
    """League-specific core blend weight, based on training counts per target."""
    if strength <= 0:
        raise ValueError("Positive pooling strength required")
    out = pd.DataFrame(index=evaluation.index)
    for target in TARGETS:
        counts = train_core.groupby("league_id")[target].count()
        n = evaluation.league_id.map(counts).fillna(0).to_numpy(dtype=float)
        out[target] = n / (n + strength)
    return out


def population_shift(train):
    """Describe training population overlap and label availability."""
    core = train.loc[train.is_core_match]
    other = train.loc[~train.is_core_match]
    distributions = {}
    for key in ("league_id", "season_id"):
        p = core[key].value_counts(normalize=True, dropna=False)
        q = other[key].value_counts(normalize=True, dropna=False)
        p, q = p.align(q, fill_value=0)
        distributions[key] = {"total_variation_core_vs_noncore": float((p-q).abs().sum()/2),
                              "core_categories": int((p > 0).sum()), "noncore_categories": int((q > 0).sum()),
                              "shared_categories": int(((p > 0) & (q > 0)).sum())}
    return {"core_n": len(core), "noncore_n": len(other), "distributions": distributions,
            "labels": {t: {"core": int(core[t].notna().sum()), "noncore": int(other[t].notna().sum()),
                            "core_mean": float(core[t].mean()) if core[t].notna().any() else None,
                            "noncore_mean": float(other[t].mean()) if other[t].notna().any() else None}
                       for t in TARGETS}}
