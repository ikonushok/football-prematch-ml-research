"""Run the feed1 lagged neutral-event-profile ablation on F1-F3 only."""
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
    selected = [row for row in rows if row["experiment_id"] == "E006"]
    if not fields or any(None in row for row in rows) or len(selected) != 1 or selected[0]["status"] not in {"planned", "ready"}:
        raise ValueError("E006 must exist once with planned or ready status")
    return fields, rows, selected[0]
def register(path, fields, rows, row, status, best, runtime):
    row.update(status=status, hyperparameters="E005 shallow_15; feed1 top-20 neutral codes; min_train_matches=500", fit_policy="event vocabulary selected train-only; one fold-local imputer and GBDT fit per target; frozen during evaluation", runtime_seconds=str(runtime), artifact="experiments/results/E006/metrics.json", notes=f"Feed1 event-profile scenario ablation; event_time < synthetic +3h availability; publication time remains unverified; December and spring not read; selection={status}.")
    for column, metric in METRIC_COLUMNS.items(): row[column] = str(best["macro_mean"][metric])
    temp = path.with_suffix(".e006.tmp")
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
    from src.event_profiles import aggregate_completed_events, build_lagged_event_profiles, event_profile_feature_columns, select_event_codes
    from src.experiment_selection import compare_to_baseline
    from src.poisson_gbdt import default_gbdt_feature_columns, fit_poisson_gbdt_models, predict_poisson_gbdt_models
    from src.temporal_features import build_point_in_time_features
    config = json.loads((ROOT / "configs/e006.json").read_text())
    np.random.seed(config["seed"])
    if config["event_availability"] != "scenario_only_event_time_strictly_before_fixed_result_availability":
        raise ValueError("E006 event availability contract changed unexpectedly")
    baseline_path = ROOT / "experiments/results/E005/metrics.json"
    if not baseline_path.is_file(): raise FileNotFoundError("E005 metrics are required")
    baseline = json.loads(baseline_path.read_text())["selected"]["folds"]
    registry = ROOT / "experiments/experiment_log.csv"; fields, rows, row = load_registry(registry)
    result_dir = ROOT / "experiments/results/E006"
    if result_dir.exists(): raise FileExistsError(f"{result_dir} already exists; inspect it before rerun")
    event_path = ROOT / config["event_feed"]
    if not event_path.is_file(): raise FileNotFoundError(event_path)
    if args.check:
        print("E006 preflight: feed1 only; neutral train-only vocabulary; event-time +3h scenario; December and spring disabled."); return 0
    started = time.perf_counter()
    print("E006 [1/6] loading core/open matches", flush=True)
    core, open_matches = pd.read_parquet(ROOT / "data/core_matches.parquet"), pd.read_parquet(ROOT / "data/open_matches.parquet")
    print(f"E006 [1/6] loaded: core={len(core):,}, open={len(open_matches):,}", flush=True)
    print("E006 [2/6] building point-in-time base features", flush=True)
    available = attach_fixed_result_availability(build_canonical_matches(open_matches, core), delay_hours=config["availability_delay_hours"])
    base_by_id, available_by_id = build_point_in_time_features(available).set_index("match_id"), available.set_index("match_id")
    print(f"E006 [2/6] base features ready: {len(base_by_id):,} matches", flush=True)
    print("E006 [3/6] scanning and aggregating feed1 events; this is the longest stage", flush=True)
    event_counts, aggregation = aggregate_completed_events(str(event_path), available)
    print(f"E006 [3/6] event aggregation ready: scanned={aggregation['scanned_events']:,}, retained={aggregation['retained_events']:,}, groups={len(event_counts):,}", flush=True)
    truth, train_ids, candidates = {}, {}, {}
    print("E006 [4/6] preparing temporal folds", flush=True)
    for fold in config["folds"]:
        start, end = pd.Timestamp(fold["start"]), pd.Timestamp(fold["end"])
        fold_id = fold["id"]
        truth[fold_id] = core.loc[(core.kickoff_utc >= start) & (core.kickoff_utc < end)].set_index("match_id").loc[:, list(TARGETS)]
        train_ids[fold_id] = available.loc[(available.kickoff_utc < start) & (available.availability_time < start), "match_id"]
        if set(train_ids[fold_id]) & set(truth[fold_id].index): raise ValueError(f"{fold_id} train/evaluation overlap")
    folds, vocabularies = {}, {}
    print("E006 [5/6] fitting and evaluating fold-local event GBDT models", flush=True)
    from tqdm.auto import tqdm
    for fold in tqdm(config["folds"], desc="E006: evaluate folds", unit="fold"):
        fold_id = fold["id"]
        codes = select_event_codes(event_counts, pd.Index(train_ids[fold_id]), min_train_matches=config["min_train_matches_per_code"], max_codes=config["max_codes"])
        if not codes: raise ValueError(f"No eligible event codes for {fold_id}")
        print(f"E006 [{fold_id}] selected {len(codes)} train-only event codes", flush=True)
        event_features = build_lagged_event_profiles(available, event_counts, codes).set_index("match_id")
        columns = [*default_gbdt_feature_columns(), *event_profile_feature_columns(codes)]
        features = base_by_id.join(event_features, how="left")
        models, fitted = fit_poisson_gbdt_models(features.loc[train_ids[fold_id]].reset_index(), available_by_id.loc[train_ids[fold_id], list(TARGETS)], feature_columns=columns, **config["model"])
        predictions = predict_poisson_gbdt_models(models, features.loc[truth[fold_id].index].reset_index(), feature_columns=fitted)
        folds[fold_id] = count_metrics(truth[fold_id], predictions.loc[truth[fold_id].index])
        vocabularies[fold_id] = codes
    print("E006 [6/6] comparing against E005 and writing artifacts", flush=True)
    candidate = {"id": "feed1_lagged_profiles", "folds": folds, "macro_mean": macro(folds), "selection": compare_to_baseline(folds, baseline, tolerance=config["selection"]["metric_tolerance"])}
    status, runtime = ("completed" if candidate["selection"]["accepted"] else "rejected"), round(time.perf_counter() - started, 3)
    result_dir.mkdir(parents=True); write_json(result_dir / "run_status.json", {"experiment_id":"E006", "status":status, "runtime_seconds":runtime, "locked_holdout_read":False, "spring_read":False, "event_availability":config["event_availability"]}); write_json(result_dir / "metrics.json", {"baseline":"E005", "event_feed":config["event_feed"], "event_aggregation":aggregation, "fold_vocabularies":vocabularies, "selected":candidate, "selection_status":status})
    register(registry, fields, rows, row, status, candidate, runtime); print(f"E006 {status}; inspect metrics.json before advancing the ladder.")
if __name__ == "__main__": raise SystemExit(main())
