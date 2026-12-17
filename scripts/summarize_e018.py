"""Diagnostic subgroup scores for the E018 core evaluation."""
import json
from pathlib import Path
from summarize_e017b import macro


def summarize(frames, out):
    result = {}
    candidates = ("core_open", "core_core", "weighted", "pooled", "core_25", "core_50")
    for col in ("core_history_bucket", "coverage_bucket", "league_id"):
        groups = {}
        values = set().union(*(set(f[col].astype(str)) for f in frames))
        for value in sorted(values):
            parts = [f.loc[f[col].astype(str) == value] for f in frames]
            if col == "league_id" and sum(map(len, parts)) < 100:
                continue
            comparisons = {}
            for name in candidates:
                scores = [macro(p, "open", name) if len(p) >= 30 else None for p in parts]
                valid = [s for s in scores if s is not None]
                comparisons[name] = {"fold_scores": scores, "score": sum(valid)/len(valid) if valid else None}
            groups[value] = {"fold_n": list(map(len, parts)), "vs_open": comparisons}
        result[col] = groups
    (Path(out) / "segments.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
