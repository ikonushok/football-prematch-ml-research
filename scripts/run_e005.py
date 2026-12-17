"""Run compact fold-local Poisson GBDT candidates on F1-F3 only."""
import argparse, csv, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ[key] = str(min(16, os.cpu_count() or 1))
os.chdir(ROOT); sys.path.insert(0, str(ROOT))

METRIC_COLUMNS = {"mae_home_goals": "MAE_home_goals_90", "mae_away_goals": "MAE_away_goals_90", "mae_home_corners": "MAE_home_corners_90", "mae_away_corners": "MAE_away_corners_90", "poisson_dev_home_goals": "deviance_home_goals_90", "poisson_dev_away_goals": "deviance_away_goals_90", "poisson_dev_home_corners": "deviance_home_corners_90", "poisson_dev_away_corners": "deviance_away_corners_90", "mae_total_goals": "MAE_total_goals", "mae_total_corners": "MAE_total_corners"}

def write_json(path, data): path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
def macro(folds): return {key: sum(folds[f][key]["value"] for f in folds) / len(folds) for key in next(iter(folds.values()))}
def load_registry(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle); fields, rows = reader.fieldnames, list(reader)
    if not fields or any(None in row for row in rows): raise ValueError("Malformed experiment registry")
    selected = [row for row in rows if row["experiment_id"] == "E005"]
    if len(selected) != 1 or selected[0]["status"] not in {"planned", "ready"}: raise ValueError("E005 must exist once with planned or ready status")
    return fields, rows, selected[0]
def register(path, fields, rows, row, status, best, runtime):
    params = {key: best[key] for key in ("learning_rate", "max_iter", "max_leaf_nodes", "min_samples_leaf", "l2_regularization")}
    row.update(status=status, hyperparameters=json.dumps(params, sort_keys=True), fit_policy="one fold-local imputer and GBDT fit per target and candidate; frozen during evaluation", runtime_seconds=str(runtime), artifact="experiments/results/E005/metrics.json", notes=f"Compact Poisson GBDT; F1-F3 only; primary 3h availability; December and spring not read; selection={status}.")
    for column, metric in METRIC_COLUMNS.items(): row[column] = str(best["macro_mean"][metric])
    temp = path.with_suffix(".e005.tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    temp.replace(path)

def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--check", action="store_true"); args = parser.parse_args()
    import numpy as np
    import pandas as pd
    from src.availability import attach_fixed_result_availability
    from src.canonical_matches import build_canonical_matches
    from src.count_metrics import TARGETS, count_metrics
    from src.experiment_selection import compare_to_baseline
    from src.poisson_gbdt import default_gbdt_feature_columns, fit_poisson_gbdt_models, predict_poisson_gbdt_models
    from src.temporal_features import build_point_in_time_features
    config = json.loads((ROOT / "configs/e005.json").read_text())
    np.random.seed(config["seed"])
    baseline_path = ROOT / "experiments/results/E004/metrics.json"
    if not baseline_path.is_file(): raise FileNotFoundError("E004 metrics are required")
    baseline = json.loads(baseline_path.read_text())["selected"]["folds"]
    registry = ROOT / "experiments/experiment_log.csv"; fields, rows, row = load_registry(registry)
    result_dir = ROOT / "experiments/results/E005"
    if result_dir.exists(): raise FileExistsError(f"{result_dir} already exists; inspect it before rerun")
    if args.check:
        print("E005 preflight: fold-local Poisson GBDT on F1-F3; December and spring disabled."); return 0
    started = time.perf_counter()
    core, open_matches = pd.read_parquet(ROOT / "data/core_matches.parquet"), pd.read_parquet(ROOT / "data/open_matches.parquet")
    available = attach_fixed_result_availability(build_canonical_matches(open_matches, core), delay_hours=config["availability_delay_hours"])
    features_by_id, available_by_id = build_point_in_time_features(available).set_index("match_id"), available.set_index("match_id")
    truth, train_ids = {}, {}
    for fold in config["folds"]:
        start, end = pd.Timestamp(fold["start"]), pd.Timestamp(fold["end"])
        truth[fold["id"]] = core.loc[(core.kickoff_utc >= start) & (core.kickoff_utc < end)].set_index("match_id").loc[:, list(TARGETS)]
        train_ids[fold["id"]] = available.loc[(available.kickoff_utc < start) & (available.availability_time < start), "match_id"]
        if set(train_ids[fold["id"]]) & set(truth[fold["id"]].index): raise ValueError(f"{fold['id']} train/evaluation overlap")
    columns, candidates = default_gbdt_feature_columns(), {}
    for candidate in config["candidates"]:
        folds = {}
        for fold in config["folds"]:
            fold_id, ids = fold["id"], train_ids[fold["id"]]
            models, fitted = fit_poisson_gbdt_models(features_by_id.loc[ids].reset_index(), available_by_id.loc[ids, list(TARGETS)], feature_columns=columns, **{key: candidate[key] for key in ("learning_rate", "max_iter", "max_leaf_nodes", "min_samples_leaf", "l2_regularization")})
            predictions = predict_poisson_gbdt_models(models, features_by_id.loc[truth[fold_id].index].reset_index(), feature_columns=fitted)
            folds[fold_id] = count_metrics(truth[fold_id], predictions.loc[truth[fold_id].index])
        candidates[candidate["id"]] = {**candidate, "folds": folds, "macro_mean": macro(folds), "selection": compare_to_baseline(folds, baseline, tolerance=config["selection"]["metric_tolerance"])}
    accepted = [candidate for candidate in candidates.values() if candidate["selection"]["accepted"]]; pool = accepted or list(candidates.values())
    best = min(pool, key=lambda item: (item["selection"]["overall_score"], item["max_leaf_nodes"], item["max_iter"]))
    status, runtime = ("completed" if best["selection"]["accepted"] else "rejected"), round(time.perf_counter() - started, 3)
    result_dir.mkdir(parents=True); write_json(result_dir / "run_status.json", {"experiment_id":"E005", "status":status, "runtime_seconds":runtime, "selected_candidate":best["id"], "locked_holdout_read":False, "spring_read":False, "fit_policy":"one fold-local imputer and GBDT fit per target and candidate; frozen during evaluation"}); write_json(result_dir / "metrics.json", {"baseline":"E004", "feature_columns":columns, "candidates":candidates, "selected":best, "selection_status":status})
    register(registry, fields, rows, row, status, best, runtime); print(f"E005 {status}; inspect metrics.json before advancing the ladder.")
if __name__ == "__main__": raise SystemExit(main())
