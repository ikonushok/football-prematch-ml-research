"""Run E001 on development folds only; December and spring are never read."""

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


def registry_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields, rows = reader.fieldnames, list(reader)
    selected = [row for row in rows if row["experiment_id"] == "E001"]
    if len(selected) != 1 or selected[0]["status"] not in {"planned", "ready"}:
        raise ValueError("E001 must exist once with planned or ready status")
    return fields, rows, selected[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate inputs and registry without evaluation")
    args = parser.parse_args()

    import pandas as pd
    from src.availability import attach_fixed_result_availability
    from src.canonical_matches import build_canonical_matches
    from src.count_metrics import TARGETS, count_metrics
    from src.league_baseline import predict_league_priors
    from src.temporal_features import build_point_in_time_features

    config = json.loads((ROOT / "configs/e001.json").read_text())
    policy = json.loads((ROOT / config["availability_policy"]).read_text())
    if policy["result_availability"] != {"kind": "fixed_kickoff_lag", "delay_hours": 3}:
        raise ValueError("E001 requires the approved primary 3-hour scenario")
    fields, rows, registry_row = registry_rows(ROOT / "experiments/experiment_log.csv")
    result_dir = ROOT / "experiments/results/E001"
    if result_dir.exists():
        raise FileExistsError(f"{result_dir} already exists; preserve evidence before rerun")
    for path in (ROOT / "data/core_matches.parquet", ROOT / "data/open_matches.parquet"):
        if not path.is_file():
            raise FileNotFoundError(path)
    print("E001 preflight: development folds F1-F3 only; December and spring disabled.")
    if args.check:
        return 0

    start = time.perf_counter()
    core = pd.read_parquet(ROOT / "data/core_matches.parquet")
    open_matches = pd.read_parquet(ROOT / "data/open_matches.parquet")
    canonical = build_canonical_matches(open_matches, core)
    available = attach_fixed_result_availability(canonical, delay_hours=3)
    features = build_point_in_time_features(available)

    fold_truth = {}
    evaluation_ids = set()
    for fold in config["folds"]:
        start_time, end_time = pd.Timestamp(fold["start"]), pd.Timestamp(fold["end"])
        truth = core.loc[(core["kickoff_utc"] >= start_time) & (core["kickoff_utc"] < end_time)]
        fold_truth[fold["id"]] = truth.set_index("match_id").loc[:, list(TARGETS)]
        evaluation_ids.update(fold_truth[fold["id"]].index)
    predictions = predict_league_priors(features.loc[features["match_id"].isin(evaluation_ids)])

    fold_metrics = {}
    for fold in config["folds"]:
        truth = fold_truth[fold["id"]]
        fold_metrics[fold["id"]] = count_metrics(truth, predictions.loc[truth.index])

    metric_names = next(iter(fold_metrics.values())).keys()
    macro = {name: sum(fold_metrics[fold][name]["value"] for fold in fold_metrics) / len(fold_metrics) for name in metric_names}
    status = {
        "experiment_id": "E001",
        "status": "completed",
        "availability_policy": policy,
        "folds": config["folds"],
        "locked_holdout_read": False,
        "spring_read": False,
        "fit_policy": config["fit_policy"],
        "runtime_seconds": round(time.perf_counter() - start, 3),
    }
    result_dir.mkdir(parents=True)
    write_json(result_dir / "run_status.json", status)
    write_json(result_dir / "metrics.json", {"folds": fold_metrics, "macro_mean": macro})

    mapping = {
        "mae_home_goals": "MAE_home_goals_90", "mae_away_goals": "MAE_away_goals_90",
        "mae_home_corners": "MAE_home_corners_90", "mae_away_corners": "MAE_away_corners_90",
        "poisson_dev_home_goals": "deviance_home_goals_90", "poisson_dev_away_goals": "deviance_away_goals_90",
        "poisson_dev_home_corners": "deviance_home_corners_90", "poisson_dev_away_corners": "deviance_away_corners_90",
        "mae_total_goals": "MAE_total_goals", "mae_total_corners": "MAE_total_corners",
    }
    registry_row["status"] = "completed"
    registry_row["runtime_seconds"] = str(status["runtime_seconds"])
    registry_row["artifact"] = "experiments/results/E001/metrics.json"
    registry_row["notes"] = "F1-F3 macro mean; primary 3h availability scenario; December and spring not read."
    for column, metric in mapping.items():
        registry_row[column] = str(macro[metric])
    registry = ROOT / "experiments/experiment_log.csv"
    temp = registry.with_suffix(".e001.tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(registry)
    print("E001 completed; inspect metrics.json before making any model-selection claim.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
