"""Diagnostics for aligned, out-of-fold count expectations."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.feature_state import TARGETS


def calibration(y, prediction):
    y, p = np.asarray(y, dtype=float), np.asarray(prediction, dtype=float)
    ok = np.isfinite(y) & (y >= 0) & np.isfinite(p) & (p >= 0)
    y, p = y[ok], p[ok]
    if not len(y):
        return {"n": 0}
    slope = float(np.cov(p, y, ddof=0)[0, 1] / np.var(p)) if np.var(p) > 1e-12 else None
    residual = y - p
    return {"n": len(y), "mean_y": float(y.mean()), "mean_prediction": float(p.mean()),
            "bias_prediction_minus_y": float(-residual.mean()), "mae": float(np.abs(residual).mean()),
            "calibration_slope_ols": slope,
            "calibration_intercept_ols": None if slope is None else float(y.mean() - slope * p.mean()),
            "residual_variance": float(residual.var()), "prediction_sd": float(p.std())}


def paired_block_bootstrap(y, base, candidate, dates, *, loss="mae", seed=42, draws=1000):
    """Resample calendar weeks within a fold, retaining all paired matches per week."""
    y, base, candidate = [np.asarray(v, dtype=float) for v in (y, base, candidate)]
    dates = pd.to_datetime(pd.Series(dates)).dt.to_period("W-SUN").astype(str).to_numpy()
    ok = np.isfinite(y) & (y >= 0) & np.isfinite(base) & np.isfinite(candidate)
    y, base, candidate, dates = y[ok], base[ok], candidate[ok], dates[ok]
    if not len(y):
        return {"n": 0}
    def losses(p):
        if loss == "mae":
            return np.abs(y - p)
        if loss != "deviance":
            raise ValueError(loss)
        p = np.maximum(p, 1e-9)
        term = np.zeros_like(y)
        positive = y > 0
        term[positive] = y[positive] * np.log(y[positive] / p[positive])
        return 2 * (term - y + p)
    delta = losses(candidate) - losses(base)
    grouped = pd.DataFrame({"date": dates, "delta": delta}).groupby("date")["delta"].agg(["sum", "count"])
    sums, counts = grouped["sum"].to_numpy(), grouped["count"].to_numpy()
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(grouped), size=(draws, len(grouped)))
    estimates = sums[samples].sum(axis=1) / counts[samples].sum(axis=1)
    return {"n": len(y), "weeks": len(grouped), "delta_candidate_minus_base": float(delta.mean()),
            "ci95": np.quantile(estimates, [0.025, 0.975]).tolist(), "draws": draws}


def diagnose_fold(frame, models, *, seed=42):
    """Frame has truth, kickoff and segment metadata, indexed by match_id."""
    result = {"calibration": {}, "reliability": {}, "segments": {}, "paired": {}}
    for model, predictions in models.items():
        result["calibration"][model] = {}
        result["reliability"][model] = {}
        for target in TARGETS:
            y, p = frame[target].to_numpy(dtype=float), predictions[target].to_numpy(dtype=float)
            result["calibration"][model][target] = calibration(y, p)
            valid = np.isfinite(y) & np.isfinite(p)
            if valid.any():
                bins = pd.qcut(pd.Series(p[valid]), 5, duplicates="drop")
                tab = pd.DataFrame({"y": y[valid], "p": p[valid], "bin": bins}).groupby("bin", observed=True)
                result["reliability"][model][target] = [
                    {"n": int(len(g)), "mean_y": float(g.y.mean()), "mean_prediction": float(g.p.mean())}
                    for _, g in tab]
        if model == "E005":
            continue
        result["paired"][model] = {}
        for target in TARGETS:
            result["paired"][model][target] = {
                loss: paired_block_bootstrap(frame[target], models["E005"][target], predictions[target],
                                             frame["kickoff_utc"], loss=loss, seed=seed)
                for loss in ("mae", "deviance")}
    # Segments are diagnostic only. Small groups remain visible with their n.
    for segment in ("league_id", "season_id", "month", "history_bucket", "feed1_history"):
        if segment not in frame:
            continue
        rows = []
        for value, group in frame.groupby(segment, dropna=False, observed=True):
            for target in TARGETS:
                y = group[target].to_numpy(dtype=float)
                p = models["E005"].loc[group.index, target].to_numpy(dtype=float)
                stats = calibration(y, p)
                if stats["n"]:
                    rows.append({"segment": str(value), "target": target, **stats})
        result["segments"][segment] = rows
    return result


def paired_macro_bootstrap(folds, *, base, candidate, block_days=7, draws=2000, seed=42):
    """Resample time blocks independently within each fold and recompute macro ratios."""
    rng = np.random.default_rng(seed)
    fold_draws, observed = [], []
    for frame in folds:
        time = pd.to_datetime(frame["kickoff_utc"])
        block = ((time - time.min()).dt.total_seconds() // (86400 * block_days)).astype(int)
        losses = []
        for target in TARGETS:
            y = frame[target].to_numpy(dtype=float)
            b = frame[f"{base}__{target}"].to_numpy(dtype=float)
            c = frame[f"{candidate}__{target}"].to_numpy(dtype=float)
            for kind in ("mae", "deviance"):
                def loss(p):
                    if kind == "mae":
                        return np.abs(y-p)
                    safe = np.maximum(p, 1e-9)
                    term = np.zeros_like(y)
                    positive = y > 0
                    term[positive] = y[positive] * np.log(y[positive] / safe[positive])
                    return 2 * (term - y + safe)
                losses.append((loss(b), loss(c), np.isfinite(y) & (y >= 0)))
        for h, a in (TARGETS[:2], TARGETS[2:]):
            y = (frame[h] + frame[a]).to_numpy(dtype=float)
            b = (frame[f"{base}__{h}"] + frame[f"{base}__{a}"]).to_numpy(dtype=float)
            c = (frame[f"{candidate}__{h}"] + frame[f"{candidate}__{a}"]).to_numpy(dtype=float)
            losses.append((np.abs(y-b), np.abs(y-c), np.isfinite(y) & (y >= 0)))
        unique, inverse = np.unique(block.to_numpy(), return_inverse=True)
        sampled = rng.integers(0, len(unique), size=(draws, len(unique)))
        ratios, point = [], []
        for b, c, valid in losses:
            bs = np.bincount(inverse, weights=np.where(valid, b, 0), minlength=len(unique))
            cs = np.bincount(inverse, weights=np.where(valid, c, 0), minlength=len(unique))
            denominator = bs[sampled].sum(axis=1)
            if (denominator <= 0).any() or bs.sum() <= 0:
                raise ValueError("Non-positive baseline loss in bootstrap")
            ratios.append(cs[sampled].sum(axis=1) / denominator)
            point.append(cs.sum() / bs.sum())
        fold_draws.append(np.mean(ratios, axis=0))
        observed.append(float(np.mean(point)))
    estimates = np.mean(fold_draws, axis=0)
    return {"score": float(np.mean(observed)), "fold_scores": observed,
            "ci95": np.quantile(estimates, [0.025, 0.975]).tolist(),
            "block_days": block_days, "draws": draws, "seed": seed}
