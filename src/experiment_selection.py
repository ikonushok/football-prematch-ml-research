"""Fixed development-fold selection rules from ``validation_protocol.md``."""

from __future__ import annotations

from statistics import mean


def compare_to_baseline(candidate: dict, baseline: dict, *, tolerance: float = 0.05) -> dict:
    """Compare same-fold metric dictionaries without reading a locked holdout."""
    if set(candidate) != set(baseline):
        raise ValueError("Candidate and baseline folds differ")
    fold_scores, materially_worse = {}, []
    for fold in baseline:
        if set(candidate[fold]) != set(baseline[fold]):
            raise ValueError(f"Metric names differ in {fold}")
        ratios = []
        for metric, reference in baseline[fold].items():
            base_value = reference["value"]
            candidate_value = candidate[fold][metric]["value"]
            if base_value <= 0:
                raise ValueError(f"Non-positive baseline metric: {fold}/{metric}")
            ratio = candidate_value / base_value
            ratios.append(ratio)
            if ratio > 1.0 + tolerance:
                materially_worse.append({"fold": fold, "metric": metric, "ratio": ratio})
        fold_scores[fold] = mean(ratios)
    overall = mean(fold_scores.values())
    better_folds = sum(score < 1.0 for score in fold_scores.values())
    return {
        "fold_scores": fold_scores,
        "overall_score": overall,
        "better_folds": better_folds,
        "materially_worse": materially_worse,
        "accepted": overall < 1.0 and better_folds >= 2 and not materially_worse,
    }
