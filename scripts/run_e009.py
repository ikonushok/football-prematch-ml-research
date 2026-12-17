"""Evaluate a pre-registered E005/E006 weighted ensemble on F1-F3."""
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
    selected = [row for row in rows if row["experiment_id"] == "E009"]
    if not fields or any(None in row for row in rows) or len(selected) != 1 or selected[0]["status"] not in {"planned", "ready"}: raise ValueError("E009 must exist once with planned or ready status")
    return fields, rows, selected[0]
def register(path, fields, rows, row, status, best, runtime):
    row.update(status=status, hyperparameters=f"E005/E006 blend; selected weight_e006={best['weight_e006']}; grid=[0.0,0.25,0.5,0.75,1.0]", fit_policy="one fold-local fit per component; weights selected on development folds and frozen during evaluation", runtime_seconds=str(runtime), artifact="experiments/results/E009/metrics.json", notes=f"Weighted E005/E006 ensemble; F1-F3 only; primary 3h availability; December and spring not read; selection={status}.")
    for column, metric in METRIC_COLUMNS.items(): row[column] = str(best["macro_mean"][metric])
    temp = path.with_suffix(".e009.tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    temp.replace(path)
def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--check", action="store_true"); args = parser.parse_args()
    import numpy as np
    import pandas as pd
    from tqdm.auto import tqdm
    from src.availability import attach_fixed_result_availability
    from src.canonical_matches import build_canonical_matches
    from src.count_metrics import TARGETS, count_metrics
    from src.event_profiles import aggregate_completed_events, build_lagged_event_profiles, event_profile_feature_columns, select_event_codes
    from src.experiment_selection import compare_to_baseline
    from src.poisson_gbdt import default_gbdt_feature_columns, fit_poisson_gbdt_models, predict_poisson_gbdt_models
    from src.temporal_features import build_point_in_time_features
    config = json.loads((ROOT / "configs/e009.json").read_text()); np.random.seed(config["seed"])
    baseline_path = ROOT / "experiments/results/E005/metrics.json"
    if not baseline_path.is_file(): raise FileNotFoundError("E005 metrics are required")
    baseline = json.loads(baseline_path.read_text())["selected"]["folds"]
    registry = ROOT / "experiments/experiment_log.csv"; fields, rows, row = load_registry(registry)
    result_dir = ROOT / "experiments/results/E009"
    if result_dir.exists(): raise FileExistsError(f"{result_dir} already exists; inspect it before rerun")
    if args.check: print("E009 preflight: E005/E006 ensemble; fixed weight grid; F1-F3; December and spring disabled."); return 0
    started = time.perf_counter(); print("E009 [1/6] loading matches and building base features", flush=True)
    core, open_matches = pd.read_parquet(ROOT / "data/core_matches.parquet"), pd.read_parquet(ROOT / "data/open_matches.parquet")
    available = attach_fixed_result_availability(build_canonical_matches(open_matches, core), delay_hours=config["availability_delay_hours"])
    base_by_id, available_by_id = build_point_in_time_features(available).set_index("match_id"), available.set_index("match_id")
    print("E009 [2/6] scanning feed1 and building event profiles", flush=True)
    event_counts, aggregation = aggregate_completed_events(str(ROOT / "data/feed1_events.parquet"), available)
    truth, train_ids = {}, {}
    for fold in config["folds"]:
        start, end = pd.Timestamp(fold["start"]), pd.Timestamp(fold["end"]); fold_id = fold["id"]
        truth[fold_id] = core.loc[(core.kickoff_utc >= start) & (core.kickoff_utc < end)].set_index("match_id").loc[:, list(TARGETS)]
        train_ids[fold_id] = available.loc[(available.kickoff_utc < start) & (available.availability_time < start), "match_id"]
    print("E009 [3/6] fitting paired components", flush=True); paired = {}; vocabularies = {}
    base_columns = default_gbdt_feature_columns()
    for fold in tqdm(config["folds"], desc="E009: fit paired components", unit="fold"):
        fold_id, ids = fold["id"], train_ids[fold["id"]]
        event_codes = select_event_codes(event_counts, pd.Index(ids), min_train_matches=config["min_train_matches_per_code"], max_codes=config["max_codes"])
        if not event_codes: raise ValueError(f"No eligible event codes for {fold_id}")
        event_features = build_lagged_event_profiles(available, event_counts, event_codes).set_index("match_id")
        event_columns = [*base_columns, *event_profile_feature_columns(event_codes)]
        event_by_id = base_by_id.join(event_features, how="left")
        targets = available_by_id.loc[ids, list(TARGETS)]
        base_models, _ = fit_poisson_gbdt_models(base_by_id.loc[ids].reset_index(), targets, feature_columns=base_columns, **config["model"])
        event_models, _ = fit_poisson_gbdt_models(event_by_id.loc[ids].reset_index(), targets, feature_columns=event_columns, **config["model"])
        eval_ids = truth[fold_id].index
        base_pred = predict_poisson_gbdt_models(base_models, base_by_id.loc[eval_ids].reset_index(), feature_columns=base_columns)
        event_pred = predict_poisson_gbdt_models(event_models, event_by_id.loc[eval_ids].reset_index(), feature_columns=event_columns)
        paired[fold_id] = {"truth": truth[fold_id], "base": base_pred, "event": event_pred}; vocabularies[fold_id] = event_codes
    print("E009 [4/6] selecting fixed ensemble weight on development folds", flush=True); candidates = {}
    for weight in config["weights_e006"]:
        folds = {}
        for fold_id, values in paired.items():
            prediction = (1.0 - weight) * values["base"] + weight * values["event"]
            folds[fold_id] = count_metrics(values["truth"], prediction.loc[values["truth"].index])
        candidates[str(weight)] = {"weight_e006": weight, "folds": folds, "macro_mean": macro(folds), "selection": compare_to_baseline(folds, baseline, tolerance=config["selection"]["metric_tolerance"])}
    best = min(candidates.values(), key=lambda item: item["selection"]["overall_score"])
    print("E009 [5/6] comparing against E005", flush=True)
    status, runtime = ("completed" if best["selection"]["accepted"] else "rejected"), round(time.perf_counter() - started, 3)
    print("E009 [6/6] writing artifacts", flush=True)
    result_dir.mkdir(parents=True); write_json(result_dir / "run_status.json", {"experiment_id":"E009", "status":status, "runtime_seconds":runtime, "selected_weight_e006":best["weight_e006"], "locked_holdout_read":False, "spring_read":False}); write_json(result_dir / "metrics.json", {"baseline":"E005", "event_aggregation":aggregation, "fold_vocabularies":vocabularies, "candidates":candidates, "selected":best, "selection_status":status})
    register(registry, fields, rows, row, status, best, runtime); print(f"E009 {status}; selected weight_e006={best['weight_e006']}; inspect metrics.json before advancing the ladder.")
if __name__ == "__main__": raise SystemExit(main())
