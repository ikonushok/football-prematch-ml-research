"""Evaluate the registered E002 configuration under a 24-hour availability lag."""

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
    if not fields or any(None in row for row in rows):
        raise ValueError("Malformed experiment registry; fix its CSV field count before running")
    selected = [row for row in rows if row["experiment_id"] == "E002S24"]
    if len(selected) != 1 or selected[0]["status"] not in {"planned", "ready"}:
        raise ValueError("E002S24 must exist once with planned or ready status")
    return fields, rows, selected[0]


def register_result(registry, fields, rows, registry_row, *, runtime, macro):
    metric_columns = {
        "mae_home_goals": "MAE_home_goals_90", "mae_away_goals": "MAE_away_goals_90", "mae_home_corners": "MAE_home_corners_90", "mae_away_corners": "MAE_away_corners_90",
        "poisson_dev_home_goals": "deviance_home_goals_90", "poisson_dev_away_goals": "deviance_away_goals_90", "poisson_dev_home_corners": "deviance_home_corners_90", "poisson_dev_away_corners": "deviance_away_corners_90",
        "mae_total_goals": "MAE_total_goals", "mae_total_corners": "MAE_total_corners",
    }
    registry_row["status"] = "completed"
    registry_row["runtime_seconds"] = str(runtime)
    registry_row["artifact"] = "experiments/results/E002S24/metrics.json"
    registry_row["notes"] = "Sensitivity only: registered E002 k=10 with 24h availability; no model selection; December and spring not read."
    for column, metric in metric_columns.items():
        registry_row[column] = str(macro[metric])
    temporary = registry.with_suffix(".e002s24.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(registry)


def macro_metrics(fold_metrics):
    names = next(iter(fold_metrics.values())).keys()
    return {name: sum(fold_metrics[fold][name]["value"] for fold in fold_metrics) / len(fold_metrics) for name in names}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate config and prior E002 evidence without reading Parquet")
    parser.add_argument("--register-existing", action="store_true", help="Register an already completed, unregistered E002S24 artifact")
    args = parser.parse_args()

    import pandas as pd
    from src.availability import attach_fixed_result_availability
    from src.canonical_matches import build_canonical_matches
    from src.count_metrics import TARGETS, count_metrics
    from src.experiment_selection import compare_to_baseline
    from src.league_baseline import predict_shrunk_team_rates
    from src.temporal_features import build_point_in_time_features

    config = json.loads((ROOT / "configs/e002_sensitivity_24h.json").read_text())
    primary_path = ROOT / "experiments/results/E002/metrics.json"
    if not primary_path.is_file():
        raise FileNotFoundError("Registered E002 metrics are required")
    primary = json.loads(primary_path.read_text())["selected"]
    if primary["shrinkage"] != config["selected_shrinkage"]:
        raise ValueError("Sensitivity must reuse the registered E002 shrinkage")
    fields, rows, registry_row = load_registry(ROOT / "experiments/experiment_log.csv")
    result_dir = ROOT / "experiments/results/E002S24"
    registry = ROOT / "experiments/experiment_log.csv"
    if args.register_existing:
        status_path, metrics_path = result_dir / "run_status.json", result_dir / "metrics.json"
        if not status_path.is_file() or not metrics_path.is_file():
            raise FileNotFoundError("Completed E002S24 run_status.json and metrics.json are required")
        status, metrics = json.loads(status_path.read_text()), json.loads(metrics_path.read_text())
        if status.get("status") != "completed" or status.get("availability_delay_hours") != 24:
            raise ValueError("Existing artifact is not a completed 24-hour sensitivity run")
        register_result(registry, fields, rows, registry_row, runtime=status["runtime_seconds"], macro=metrics["macro_mean"])
        print("Registered existing E002S24 artifact without rerunning evaluation.")
        return 0
    if result_dir.exists():
        raise FileExistsError(f"{result_dir} already exists; inspect it before rerun")
    for path in (ROOT / "data/core_matches.parquet", ROOT / "data/open_matches.parquet"):
        if not path.is_file():
            raise FileNotFoundError(path)
    print("E002S24 preflight: registered k=10; F1-F3 only; December and spring disabled.")
    if args.check:
        return 0

    started = time.perf_counter()
    core = pd.read_parquet(ROOT / "data/core_matches.parquet")
    open_matches = pd.read_parquet(ROOT / "data/open_matches.parquet")
    canonical = build_canonical_matches(open_matches, core)
    features = build_point_in_time_features(
        attach_fixed_result_availability(canonical, delay_hours=config["availability_delay_hours"])
    )
    fold_truth, evaluation_ids = {}, set()
    for fold in config["folds"]:
        truth = core.loc[(core["kickoff_utc"] >= pd.Timestamp(fold["start"])) & (core["kickoff_utc"] < pd.Timestamp(fold["end"]))]
        fold_truth[fold["id"]] = truth.set_index("match_id").loc[:, list(TARGETS)]
        evaluation_ids.update(fold_truth[fold["id"]].index)
    predictions = predict_shrunk_team_rates(features.loc[features["match_id"].isin(evaluation_ids)], shrinkage=config["selected_shrinkage"])
    folds = {fold_id: count_metrics(truth, predictions.loc[truth.index]) for fold_id, truth in fold_truth.items()}
    comparison = compare_to_baseline(folds, primary["folds"], tolerance=0.05)
    comparison["selection_applicable"] = False
    comparison.pop("accepted")
    runtime = round(time.perf_counter() - started, 3)

    result_dir.mkdir(parents=True)
    write_json(result_dir / "run_status.json", {"experiment_id": "E002S24", "status": "completed", "runtime_seconds": runtime, "availability_delay_hours": 24, "selected_shrinkage": config["selected_shrinkage"], "locked_holdout_read": False, "spring_read": False, "purpose": config["purpose"]})
    write_json(result_dir / "metrics.json", {"primary_experiment": "E002", "purpose": config["purpose"], "folds": folds, "macro_mean": macro_metrics(folds), "ratio_to_primary_3h": comparison})

    register_result(registry, fields, rows, registry_row, runtime=runtime, macro=macro_metrics(folds))
    print("E002S24 completed; inspect metrics.json before interpreting availability sensitivity.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
