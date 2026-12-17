"""Compare sequential versus cutoff-frozen state updates with Poisson GBDT."""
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
    selected = [row for row in rows if row["experiment_id"] == "E008"]
    if not fields or any(None in row for row in rows) or len(selected) != 1 or selected[0]["status"] not in {"planned", "ready"}: raise ValueError("E008 must exist once with planned or ready status")
    return fields, rows, selected[0]
def register(path, fields, rows, row, status, best, runtime):
    row.update(status=status, hyperparameters="Poisson GBDT shallow_15; sequential versus cutoff-frozen state", fit_policy="one fold-local GBDT fit per target; frozen during evaluation; only sequential branch updates state", runtime_seconds=str(runtime), artifact="experiments/results/E008/metrics.json", notes=f"Frozen-state ablation; F1-F3 only; primary 3h availability; December and spring not read; selection={status}.")
    for column, metric in METRIC_COLUMNS.items(): row[column] = str(best["macro_mean"][metric])
    temp = path.with_suffix(".e008.tmp")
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
    from src.experiment_selection import compare_to_baseline
    from src.poisson_gbdt import default_gbdt_feature_columns, fit_poisson_gbdt_models, predict_poisson_gbdt_models
    from src.temporal_features import build_frozen_evaluation_features, build_point_in_time_features
    config = json.loads((ROOT / "configs/e008.json").read_text()); np.random.seed(config["seed"])
    baseline_path = ROOT / "experiments/results/E005/metrics.json"
    if not baseline_path.is_file(): raise FileNotFoundError("E005 metrics are required")
    baseline = json.loads(baseline_path.read_text())["selected"]["folds"]
    registry = ROOT / "experiments/experiment_log.csv"; fields, rows, row = load_registry(registry)
    result_dir = ROOT / "experiments/results/E008"
    if result_dir.exists(): raise FileExistsError(f"{result_dir} already exists; inspect it before rerun")
    if args.check: print("E008 preflight: sequential versus cutoff-frozen state; F1-F3; December and spring disabled."); return 0
    started = time.perf_counter(); print("E008 [1/4] loading matches and building sequential features", flush=True)
    core, open_matches = pd.read_parquet(ROOT / "data/core_matches.parquet"), pd.read_parquet(ROOT / "data/open_matches.parquet")
    available = attach_fixed_result_availability(build_canonical_matches(open_matches, core), delay_hours=config["availability_delay_hours"])
    sequential_by_id, available_by_id = build_point_in_time_features(available).set_index("match_id"), available.set_index("match_id")
    print("E008 [2/4] preparing fixed temporal folds", flush=True); truth, train_ids = {}, {}
    for fold in config["folds"]:
        start, end = pd.Timestamp(fold["start"]), pd.Timestamp(fold["end"]); fold_id = fold["id"]
        truth[fold_id] = core.loc[(core.kickoff_utc >= start) & (core.kickoff_utc < end)].set_index("match_id").loc[:, list(TARGETS)]
        train_ids[fold_id] = available.loc[(available.kickoff_utc < start) & (available.availability_time < start), "match_id"]
    print("E008 [3/4] fitting frozen models and evaluating both state modes", flush=True); candidates = {"sequential_state": {}, "frozen_cutoff_state": {}}
    columns = default_gbdt_feature_columns()
    for fold in tqdm(config["folds"], desc="E008: evaluate folds", unit="fold"):
        fold_id, start, ids = fold["id"], pd.Timestamp(fold["start"]), train_ids[fold["id"]]
        train_features = sequential_by_id.loc[ids].reset_index(); targets = available_by_id.loc[ids, list(TARGETS)]
        models, fitted = fit_poisson_gbdt_models(train_features, targets, feature_columns=columns, **config["model"])
        eval_ids = truth[fold_id].index
        sequential_eval = sequential_by_id.loc[eval_ids].reset_index()
        frozen_eval = build_frozen_evaluation_features(available, available.loc[available["match_id"].isin(eval_ids)], cutoff=start).set_index("match_id").loc[eval_ids].reset_index()
        for mode, eval_features in (("sequential_state", sequential_eval), ("frozen_cutoff_state", frozen_eval)):
            predictions = predict_poisson_gbdt_models(models, eval_features, feature_columns=fitted)
            candidates[mode][fold_id] = count_metrics(truth[fold_id], predictions.loc[truth[fold_id].index])
    for mode in candidates:
        candidates[mode] = {"folds": candidates[mode], "macro_mean": macro(candidates[mode]), "selection": compare_to_baseline(candidates[mode], baseline, tolerance=config["selection"]["metric_tolerance"])}
    best = min(candidates.values(), key=lambda item: item["selection"]["overall_score"]); best_id = min(candidates, key=lambda mode: candidates[mode]["selection"]["overall_score"])
    print("E008 [4/4] comparing modes and writing artifacts", flush=True)
    status, runtime = ("completed" if best["selection"]["accepted"] else "rejected"), round(time.perf_counter() - started, 3)
    result_dir.mkdir(parents=True); write_json(result_dir / "run_status.json", {"experiment_id":"E008", "status":status, "runtime_seconds":runtime, "selected_mode":best_id, "locked_holdout_read":False, "spring_read":False}); write_json(result_dir / "metrics.json", {"baseline":"E005", "candidates":candidates, "selected_mode":best_id, "selected":best, "selection_status":status})
    register(registry, fields, rows, row, status, best, runtime); print(f"E008 {status}; selected mode={best_id}; inspect metrics.json before advancing the ladder.")
if __name__ == "__main__": raise SystemExit(main())
