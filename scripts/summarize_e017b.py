"""Exploratory subgroup comparisons on saved E017B fold predictions."""
import json
from pathlib import Path
import numpy as np
from src.count_metrics import TARGETS


def macro(frame, base, candidate):
    losses = []
    for target in TARGETS:
        y = frame[target].to_numpy(dtype=float)
        b = frame[f"{base}__{target}"].to_numpy(dtype=float)
        c = frame[f"{candidate}__{target}"].to_numpy(dtype=float)
        ok = np.isfinite(y) & (y >= 0)
        if not ok.any():
            return None
        y, b, c = y[ok], b[ok], c[ok]
        losses.append((np.abs(y-b).sum(), np.abs(y-c).sum()))
        def dev(p):
            p = np.maximum(p, 1e-9)
            term = np.zeros_like(y)
            pos = y > 0
            term[pos] = y[pos] * np.log(y[pos] / p[pos])
            return (2 * (term - y + p)).sum()
        losses.append((dev(b), dev(c)))
    for h, a in (TARGETS[:2], TARGETS[2:]):
        y = (frame[h] + frame[a]).to_numpy(dtype=float)
        ok = np.isfinite(y) & (y >= 0)
        b = (frame[f"{base}__{h}"] + frame[f"{base}__{a}"]).to_numpy()
        c = (frame[f"{candidate}__{h}"] + frame[f"{candidate}__{a}"]).to_numpy()
        losses.append((np.abs(y[ok]-b[ok]).sum(), np.abs(y[ok]-c[ok]).sum()))
    if any(b <= 0 for b, _ in losses):
        return None
    return float(np.mean([c/b for b,c in losses]))


def summarize(frames, out):
    result = {}
    for col in ("history_bucket", "coverage_bucket", "league_id"):
        groups = {}
        values = set().union(*(set(f[col].astype(str)) for f in frames))
        for value in sorted(values):
            parts = [f.loc[f[col].astype(str) == value] for f in frames]
            if col == "league_id" and sum(map(len, parts)) < 100:
                continue
            comparisons = {}
            for candidate in ("season", "rank", "opposition", "strength", "round_scenario"):
                scores = [macro(p, "control", candidate) if len(p) >= 30 else None for p in parts]
                valid = [s for s in scores if s is not None]
                comparisons[candidate] = {"fold_scores": scores, "score": float(np.mean(valid)) if valid else None}
            groups[value] = {"fold_n": list(map(len, parts)), "vs_E013": comparisons}
        result[col] = groups
    (Path(out) / "segments.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
