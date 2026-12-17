"""Run fold-local Poisson GLM candidates on F1-F3 only."""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ[key] = str(min(16, os.cpu_count() or 1))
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
    selected = [row for row in rows if row["experiment_id"] == "E003"]
    if len(selected) != 1 or selected[0]["status"] not in {"planned", "ready"}:
        raise ValueError("E003 must exist once with planned or ready status")
    return fields, rows, selected[0]


def macro_metrics(fold_metrics):
    names = next(iter(fold_metrics.values())).keys()
    return {name: sum(fold_metrics[fold][name]["value"] for fold in fold_metrics) / len(fold_metrics) for name in names}


def register_result(registry, fields, rows, registry_row, *, status, alpha, runtime, macro):
    metric_columns = {
        "mae_home_goals": "MAE_home_goals_90", "mae_away_goals": "MAE_away_goals_90", "mae_home_corners": "MAE_home_corners_90", "mae_away_corners": "MAE_away_corners_90",
        "poisson_dev_home_goals": "deviance_home_goals_90", "poisson_dev_away_goals": "deviance_away_goals_90", "poisson_dev_home_corners": "deviance_home_corners_90", "poisson_dev_away_corners": "deviance_away_corners_90",
        "mae_total_goals": "MAE_total_goals", "mae_total_corners": "MAE_total_corners",
    }
    registry_row["status"] = status
    registry_row["hyperparameters"] = f"selected alpha={alpha}; grid=[0.01, 0.1, 1.0]"
    registry_row["fit_policy"] = "one fold-local fit per target and alpha; frozen during evaluation"
    registry_row["runtime_seconds"] = str(runtime)
    registry_row["artifact"] = "experiments/results/E003/metrics.json"
    registry_row["notes"] = f"Poisson GLM; F1-F3 only; primary 3h availability; December and spring not read; selection={status}."
    for column, metric in metric_columns.items():
        registry_row[column] = str(macro[metric])
    temporary = registry.with_suffix(".e003.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(registry)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate config, registry, and E002 evidence without reading Parquet")
    args = parser.parse_args()

    import pandas as pd
    from src.availability import attach_fixed_result_availability
    from src.canonical_matches import build_canonical_matches
    from src.count_metrics import TARGETS, count_metrics
    from src.experiment_selection import compare_to_baseline
    from src.poisson_glm import fit_poisson_models, predict_poisson_models
    from src.temporal_features import build_point_in_time_features

    config = json.loads((ROOT / "configs/e003.json").read_text())
    baseline_path = ROOT / "experiments/results/E002/metrics.json"
    if not baseline_path.is_file():
        raise FileNotFoundError("Registered E002 metrics are required before E003")
    baseline = json.loads(baseline_path.read_text())["selected"]["folds"]
    registry = ROOT / "experiments/experiment_log.csv"
    fields, rows, registry_row = load_registry(registry)
    result_dir = ROOT / "experiments/results/E003"
    if result_dir.exists():
        raise FileExistsError(f"{result_dir} already exists; inspect it before rerun")
    for path in (ROOT / "data/core_matches.parquet", ROOT / "data/open_matches.parquet"):
        if not path.is_file():
            raise FileNotFoundError(path)
    print("E003 preflight: fold-local GLM on F1-F3; primary 3h availability; December and spring disabled.")
    if args.check:
        return 0

    started = time.perf_counter()
    core = pd.read_parquet(ROOT / "data/core_matches.parquet")
    open_matches = pd.read_parquet(ROOT / "data/open_matches.parquet")
    canonical = build_canonical_matches(open_matches, core)
    available = attach_fixed_result_availability(canonical, delay_hours=config["availability_delay_hours"])
    features = build_point_in_time_features(available)
    feature_by_id = features.set_index("match_id")
    available_by_id = available.set_index("match_id")
    fold_truth, fold_eval_ids, fold_train_ids = {}, {}, {}
    for fold in config["folds"]:
        start_time, end_time = pd.Timestamp(fold["start"]), pd.Timestamp(fold["end"])
        truth = core.loc[(core["kickoff_utc"] >= start_time) & (core["kickoff_utc"] < end_time)]
        fold_truth[fold["id"]] = truth.set_index("match_id").loc[:, list(TARGETS)]
        fold_eval_ids[fold["id"]] = fold_truth[fold["id"]].index
        train = available.loc[(available["kickoff_utc"] < start_time) & (available["availability_time"] < start_time)]
        fold_train_ids[fold["id"]] = train["match_id"]

    candidates = {}
    for alpha in config["alpha_grid"]:
        folds = {}
        for fold in config["folds"]:
            fold_id = fold["id"]
            train_ids = fold_train_ids[fold_id]
            train_features = feature_by_id.loc[train_ids].reset_index()
            train_targets = available_by_id.loc[train_ids, list(TARGETS)]
            models, columns = fit_poisson_models(train_features, train_targets, alpha=alpha)
            eval_features = feature_by_id.loc[fold_eval_ids[fold_id]].reset_index()
            predictions = predict_poisson_models(models, eval_features, feature_columns=columns)
            folds[fold_id] = count_metrics(fold_truth[fold_id], predictions.loc[fold_truth[fold_id].index])
        candidates[str(alpha)] = {"alpha": alpha, "folds": folds, "macro_mean": macro_metrics(folds), "selection": compare_to_baseline(folds, baseline, tolerance=config["selection"]["metric_tolerance"])}

    accepted = [candidate for candidate in candidates.values() if candidate["selection"]["accepted"]]
    pool = accepted or list(candidates.values())
    best = min(pool, key=lambda item: (item["selection"]["overall_score"], item["alpha"]))
    status = "completed" if best["selection"]["accepted"] else "rejected"
    runtime = round(time.perf_counter() - started, 3)
    result_dir.mkdir(parents=True)
    write_json(result_dir / "run_status.json", {"experiment_id": "E003", "status": status, "runtime_seconds": runtime, "selected_alpha": best["alpha"], "locked_holdout_read": False, "spring_read": False, "fit_policy": "one fold-local fit per target and alpha; frozen during evaluation"})
    write_json(result_dir / "metrics.json", {"baseline": "E002", "candidates": candidates, "selected": best, "selection_status": status})
    register_result(registry, fields, rows, registry_row, status=status, alpha=best["alpha"], runtime=runtime, macro=best["macro_mean"])
    print(f"E003 {status}; inspect metrics.json before advancing the ladder.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
