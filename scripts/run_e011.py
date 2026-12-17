"""Audit historical candidates on development folds without altering historical results."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ[key] = str(min(16, os.cpu_count() or 1))
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.availability import attach_fixed_result_availability
from src.canonical_matches import build_canonical_matches
from src.count_metrics import TARGETS, count_metrics
from src.event_profiles import aggregate_completed_events, build_lagged_event_profiles, event_profile_feature_columns, select_event_codes
from src.league_baseline import predict_league_priors, predict_shrunk_team_rates
from src.negative_binomial import NegativeBinomialRegressor, fit_negative_binomial_models, predict_negative_binomial_models
from src.poisson_glm import default_feature_columns, exponential_time_weights, fit_poisson_models, predict_poisson_models
from src.poisson_gbdt import default_gbdt_feature_columns, fit_poisson_gbdt_models, predict_poisson_gbdt_models
from src.research_diagnostics import diagnose_fold
from src.temporal_features import build_frozen_evaluation_features, build_point_in_time_features

OUT = ROOT / "experiments/results/E011"
MODEL = dict(learning_rate=0.08, max_iter=120, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=1.0)
FOLDS = json.loads((ROOT / "configs/e009.json").read_text())["folds"]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def historical_audit():
    lineage = {
        "E000": {"goals": ["h_gf", "h_ga", "a_gf", "a_ga"],
                 "corners": ["h_cf", "h_ca", "a_cf", "a_ca"],
                 "source": "notebooks/take_home.ipynb; original timing risk"},
        "E001": [f"{t}_prior" for t in TARGETS],
        "E002": [column for target, attack, defence, kind in (
            ("home_goals_90", "home", "away", "goals"), ("away_goals_90", "away", "home", "goals"),
            ("home_corners_90", "home", "away", "corners"), ("away_corners_90", "away", "home", "corners"))
            for column in (f"{target}_prior", f"{attack}_{kind}_for_sum", f"{attack}_{kind}_for_n",
                           f"{defence}_{kind}_against_sum", f"{defence}_{kind}_against_n")],
        "E003": default_feature_columns(),
        "E004": default_feature_columns(include_venue=True),
        "E005": default_gbdt_feature_columns(),
        "E006": {"base": default_gbdt_feature_columns(), "event_columns_by_fold": {
            fold: event_profile_feature_columns(codes)
            for fold, codes in json.loads((ROOT / "experiments/results/E006/metrics.json").read_text())["fold_vocabularies"].items()}},
        "E007": {"features": default_gbdt_feature_columns(), "model": "GBDT goals; NB2 corners"},
        "E008": {"features": default_gbdt_feature_columns(), "model": "sequential versus cutoff-frozen state"},
        "E009": {"components": ["E005", "E006"], "weight_e006": 0.75, "vocabularies": "F1-F3_metrics.json"},
    }
    # alpha is checked but does not determine the fitted NB2 dispersion.
    x = np.array([[1., 0.], [1., 1.], [1., 2.]])
    y = np.array([1., 3., 8.])
    a, b = NegativeBinomialRegressor(alpha=0.1), NegativeBinomialRegressor(alpha=2.0)
    a.fit(x, y); b.fit(x, y)
    write_json(OUT / "lineage.json", {
        "features": lineage, "gbdt_base_count": len(default_gbdt_feature_columns()),
        "glm_base_count": len(default_feature_columns()),
        "nb_alpha_fixture": {"configured": [a.alpha, b.alpha], "estimated": [a.dispersion_, b.dispersion_],
                             "max_prediction_difference": float(np.max(np.abs(a.predict(x)-b.predict(x))))},
        "interpretation": "E003 is a regularized log-link regression on rates, not an identified latent attack/defence model. E002 averages two raw count rates. E007 uses marginal moment dispersion; configured alpha is unused in fitting.",
    })


def reconcile(fold, scores):
    mapping = {"E001": ("E001", None), "E002": ("E002", None), "E003": ("E003", None),
               "E004": ("E004", None), "E005": ("E005", None), "E006": ("E006", None),
               "E007": ("E007", None), "E008_frozen": ("E008", "frozen_cutoff_state"),
               "E009": ("E009", None), "E009_w0": ("E009", "0.0"), "E009_w1": ("E009", "1.0")}
    output = {}
    for model, (eid, key) in mapping.items():
        doc = json.loads((ROOT / f"experiments/results/{eid}/metrics.json").read_text())
        if key is not None:
            ref = doc["candidates"][key]["folds"][fold]
        elif eid == "E001":
            ref = doc["folds"][fold]
        else:
            ref = doc["selected"]["folds"][fold]
        diffs = {k: scores[model][k]["value"] - v["value"] for k, v in ref.items()}
        output[model] = {"max_abs_metric_delta": max(map(abs, diffs.values())), "metric_deltas": diffs,
                         "mask_equal": all(scores[model][k]["ids_sha256"] == v["ids_sha256"] for k, v in ref.items())}
    return output


def replay():
    started = time.perf_counter()
    print("E011 [1/4] loading development only", flush=True)
    filters = [("kickoff_utc", "<", pd.Timestamp("2025-12-01"))]
    core = pd.read_parquet("data/core_matches.parquet", filters=filters)
    opened = pd.read_parquet("data/open_matches.parquet", filters=filters)
    available = attach_fixed_result_availability(build_canonical_matches(opened, core), delay_hours=3)
    del opened
    print("E011 [2/4] building chronological state", len(available), flush=True)
    features = build_point_in_time_features(available).set_index("match_id")
    history = available.set_index("match_id")
    print("E011 [3/4] scanning feed1 for development IDs", flush=True)
    counts, aggregation = aggregate_completed_events("data/feed1_events.parquet", available)
    write_json(OUT / "event_scan.json", aggregation)
    for fold in FOLDS:
        fold_id = fold["id"]
        start, end = pd.Timestamp(fold["start"]), pd.Timestamp(fold["end"])
        truth = core.loc[(core.kickoff_utc >= start) & (core.kickoff_utc < end)].set_index("match_id")
        train_ids = history.index[(history.kickoff_utc < start) & (history.availability_time < start)]
        assert not train_ids.intersection(truth.index).size
        print(f"E011 [4/4] {fold_id}: train={len(train_ids)} eval={len(truth)}", flush=True)
        train = features.loc[train_ids].reset_index()
        evaluation = features.loc[truth.index].reset_index()
        targets = history.loc[train_ids, list(TARGETS)]
        predictions = {"E001": predict_league_priors(evaluation),
                       "E002": predict_shrunk_team_rates(evaluation, shrinkage=10)}
        models, cols = fit_poisson_models(train, targets, alpha=0.1)
        predictions["E003"] = predict_poisson_models(models, evaluation, feature_columns=cols)
        cols = default_feature_columns(include_venue=True)
        weights = exponential_time_weights(history.loc[train_ids, "kickoff_utc"], cutoff=start, half_life_days=90)
        models, cols = fit_poisson_models(train, targets, alpha=0.1, feature_columns=cols, sample_weight=weights)
        predictions["E004"] = predict_poisson_models(models, evaluation, feature_columns=cols)
        # One explicit RNG seed per fold for paired components. Historical estimators
        # used random_state=None and consumed a shared global RNG stream.
        np.random.seed(42)
        models, cols = fit_poisson_gbdt_models(train, targets, **MODEL)
        predictions["E005"] = predict_poisson_gbdt_models(models, evaluation, feature_columns=cols)
        frozen = build_frozen_evaluation_features(available, available.loc[available.match_id.isin(truth.index)], cutoff=start)
        predictions["E008_frozen"] = predict_poisson_gbdt_models(models, frozen, feature_columns=cols)
        nb, _ = fit_negative_binomial_models(train, targets, feature_columns=cols, alpha=0.1, l2_regularization=1.0, max_iter=100)
        predictions["E007"] = predictions["E005"].copy()
        corners = ["home_corners_90", "away_corners_90"]
        predictions["E007"].loc[:, corners] = predict_negative_binomial_models(nb, evaluation, feature_columns=cols)
        codes = select_event_codes(counts, train_ids, min_train_matches=500, max_codes=20)
        event = build_lagged_event_profiles(available, counts, codes).set_index("match_id")
        columns = [*cols, *event_profile_feature_columns(codes)]
        full = features.join(event)
        np.random.seed(42)
        models, _ = fit_poisson_gbdt_models(full.loc[train_ids].reset_index(), targets, feature_columns=columns, **MODEL)
        predictions["E006"] = predict_poisson_gbdt_models(models, full.loc[truth.index].reset_index(), feature_columns=columns)
        predictions["E009_w0"] = predictions["E005"].copy()
        predictions["E009_w1"] = predictions["E006"].copy()
        predictions["E009"] = 0.25 * predictions["E005"] + 0.75 * predictions["E006"]
        scores = {name: count_metrics(truth.loc[:, list(TARGETS)], p.loc[truth.index]) for name, p in predictions.items()}
        frame = truth.loc[:, [c for c in ["kickoff_utc", "league_id", "season_id", *TARGETS] if c in truth]].copy()
        frame["month"] = frame.kickoff_utc.dt.strftime("%Y-%m")
        hist = features.loc[truth.index, ["home_history_matches", "away_history_matches"]].min(axis=1)
        frame["history_bucket"] = pd.cut(hist, [-1, 0, 4, 19, np.inf], labels=["0", "1-4", "5-19", "20+"]).astype(str)
        frame["feed1_history"] = event.loc[truth.index].notna().any(axis=1).astype(int)
        for name, pred in predictions.items():
            for target in TARGETS:
                frame[f"{name}__{target}"] = pred.loc[truth.index, target]
        frame.to_parquet(OUT / f"{fold_id}.parquet")
        write_json(OUT / f"{fold_id}_metrics.json", {"scores": scores, "historical_reconciliation": reconcile(fold_id, scores),
                   "vocabulary": codes, "nb_dispersion": {k: v.dispersion_ for k,v in nb["models"].items()}})
        print(f"E011 {fold_id} saved", flush=True)
    write_json(OUT / "run_status.json", {"experiment_id": "E011", "status": "replayed", "runtime_seconds": round(time.perf_counter()-started, 3),
               "seed": 42, "availability_hours": 3, "spring_read": False, "december_read": False,
               "note": "Explicit paired seed differs from historical global RNG stream; historical results preserved."})


def diagnose():
    for fold in FOLDS:
        fid = fold["id"]
        frame = pd.read_parquet(OUT / f"{fid}.parquet")
        names = ["E001", "E002", "E003", "E004", "E005", "E006", "E007", "E008_frozen", "E009"]
        models = {n: frame[[f"{n}__{t}" for t in TARGETS]].rename(columns={f"{n}__{t}": t for t in TARGETS}) for n in names}
        write_json(OUT / f"{fid}_diagnostics.json", diagnose_fold(frame, models))
        print(f"E011 {fid} diagnostics saved", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnose", action="store_true")
    args = parser.parse_args()
    if args.diagnose:
        diagnose()
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        if any(OUT.iterdir()):
            raise FileExistsError("E011 output is not empty. Preserve existing evidence and inspect before rerun.")
        historical_audit()
        replay()
