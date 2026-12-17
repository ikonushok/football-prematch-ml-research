"""Run E002 shrinkage candidates on F1-F3; never read December or spring."""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def load_registry(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields, rows = reader.fieldnames, list(reader)
    selected = [row for row in rows if row["experiment_id"] == "E002"]
    if len(selected) != 1 or selected[0]["status"] not in {"planned", "ready"}:
        raise ValueError("E002 must exist once with planned or ready status")
    return fields, rows, selected[0]


def macro_metrics(fold_metrics):
    names = next(iter(fold_metrics.values())).keys()
    return {name: sum(fold_metrics[fold][name]["value"] for fold in fold_metrics) / len(fold_metrics) for name in names}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate inputs and registry without reading Parquet")
    args = parser.parse_args()

    import pandas as pd
    from src.availability import attach_fixed_result_availability
    from src.canonical_matches import build_canonical_matches
    from src.count_metrics import TARGETS, count_metrics
    from src.experiment_selection import compare_to_baseline
    from src.league_baseline import predict_shrunk_team_rates
    from src.temporal_features import build_point_in_time_features

    config = json.loads((ROOT / "configs/e002.json").read_text())
    policy = json.loads((ROOT / config["availability_policy"]).read_text())
    if policy["result_availability"] != {"kind": "fixed_kickoff_lag", "delay_hours": 3}:
        raise ValueError("E002 requires the approved primary 3-hour scenario")
    baseline_path = ROOT / "experiments/results/E001/metrics.json"
    if not baseline_path.is_file():
        raise FileNotFoundError("E001 metrics are required before E002")
    baseline = json.loads(baseline_path.read_text())["folds"]
    fields, rows, registry_row = load_registry(ROOT / "experiments/experiment_log.csv")
    result_dir = ROOT / "experiments/results/E002"
    if result_dir.exists():
        raise FileExistsError(f"{result_dir} already exists; inspect it before rerun")
    for path in (ROOT / "data/core_matches.parquet", ROOT / "data/open_matches.parquet"):
        if not path.is_file():
            raise FileNotFoundError(path)
    print("E002 preflight: F1-F3 only; fixed 3h availability; December and spring disabled.")
    if args.check:
        return 0

    start = time.perf_counter()
    core = pd.read_parquet(ROOT / "data/core_matches.parquet")
    open_matches = pd.read_parquet(ROOT / "data/open_matches.parquet")
    canonical = build_canonical_matches(open_matches, core)
    features = build_point_in_time_features(attach_fixed_result_availability(canonical, delay_hours=3))
    fold_truth, evaluation_ids = {}, set()
    for fold in config["folds"]:
        truth = core.loc[(core["kickoff_utc"] >= pd.Timestamp(fold["start"])) & (core["kickoff_utc"] < pd.Timestamp(fold["end"]))]
        fold_truth[fold["id"]] = truth.set_index("match_id").loc[:, list(TARGETS)]
        evaluation_ids.update(fold_truth[fold["id"]].index)
    evaluation_features = features.loc[features["match_id"].isin(evaluation_ids)]

    candidates = {}
    for shrinkage in config["shrinkage_grid"]:
        predictions = predict_shrunk_team_rates(evaluation_features, shrinkage=shrinkage)
        folds = {fold_id: count_metrics(truth, predictions.loc[truth.index]) for fold_id, truth in fold_truth.items()}
        candidates[str(shrinkage)] = {"shrinkage": shrinkage, "folds": folds, "macro_mean": macro_metrics(folds), "selection": compare_to_baseline(folds, baseline, tolerance=config["selection"]["metric_tolerance"])}

    accepted = [candidate for candidate in candidates.values() if candidate["selection"]["accepted"]]
    pool = accepted or list(candidates.values())
    best = min(pool, key=lambda item: (item["selection"]["overall_score"], item["shrinkage"]))
    status = "completed" if best["selection"]["accepted"] else "rejected"
    runtime = round(time.perf_counter() - start, 3)
    result_dir.mkdir(parents=True)
    write_json(result_dir / "run_status.json", {"experiment_id": "E002", "status": status, "runtime_seconds": runtime, "availability_policy": policy, "locked_holdout_read": False, "spring_read": False, "feature_set": config["feature_set"], "selected_shrinkage": best["shrinkage"]})
    write_json(result_dir / "metrics.json", {"baseline": "E001", "candidates": candidates, "selected": best, "selection_status": status})

    metric_columns = {
        "mae_home_goals": "MAE_home_goals_90", "mae_away_goals": "MAE_away_goals_90", "mae_home_corners": "MAE_home_corners_90", "mae_away_corners": "MAE_away_corners_90",
        "poisson_dev_home_goals": "deviance_home_goals_90", "poisson_dev_away_goals": "deviance_away_goals_90", "poisson_dev_home_corners": "deviance_home_corners_90", "poisson_dev_away_corners": "deviance_away_corners_90",
        "mae_total_goals": "MAE_total_goals", "mae_total_corners": "MAE_total_corners",
    }
    registry_row["status"] = status
    registry_row["hyperparameters"] = f"selected shrinkage={best['shrinkage']}; grid={config['shrinkage_grid']}"
    registry_row["fit_policy"] = "no estimator fit; deterministic FeatureState updates only"
    registry_row["runtime_seconds"] = str(runtime)
    registry_row["artifact"] = "experiments/results/E002/metrics.json"
    registry_row["notes"] = f"{config['feature_set']}; F1-F3 only; primary 3h availability; December and spring not read; selection={status}."
    for column, metric in metric_columns.items():
        registry_row[column] = str(best["macro_mean"][metric])
    registry = ROOT / "experiments/experiment_log.csv"
    temporary = registry.with_suffix(".e002.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(registry)
    print(f"E002 {status}; inspect metrics.json before advancing the ladder.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
