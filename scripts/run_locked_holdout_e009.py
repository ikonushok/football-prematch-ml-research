"""Evaluate the locked E009 ensemble once on December 2025."""
import json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ[key] = str(min(16, os.cpu_count() or 1))
os.chdir(ROOT); sys.path.insert(0, str(ROOT))

def write_json(path, data): path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")

def main():
    import numpy as np
    import pandas as pd
    from tqdm.auto import tqdm
    from src.availability import attach_fixed_result_availability
    from src.canonical_matches import build_canonical_matches
    from src.count_metrics import TARGETS, count_metrics
    from src.event_profiles import aggregate_completed_events, build_lagged_event_profiles, event_profile_feature_columns, select_event_codes
    from src.poisson_gbdt import default_gbdt_feature_columns, fit_poisson_gbdt_models, predict_poisson_gbdt_models
    from src.temporal_features import build_point_in_time_features
    e009 = json.loads((ROOT / "experiments/results/E009/metrics.json").read_text())
    selected_weight = e009["selected"]["weight_e006"]
    if selected_weight != 0.75:
        raise ValueError(f"Expected locked E009 weight 0.75, found {selected_weight}")
    output_dir = ROOT / "experiments/results/E009/holdout_private"
    if output_dir.exists():
        raise FileExistsError(f"{output_dir} already exists; locked holdout must be evaluated once")
    cutoff, end = pd.Timestamp("2025-12-01"), pd.Timestamp("2026-01-01")
    started = time.perf_counter(); print("Holdout [1/5] loading development and December matches", flush=True)
    core, open_matches = pd.read_parquet(ROOT / "data/core_matches.parquet"), pd.read_parquet(ROOT / "data/open_matches.parquet")
    available = attach_fixed_result_availability(build_canonical_matches(open_matches, core), delay_hours=3)
    base_by_id, available_by_id = build_point_in_time_features(available).set_index("match_id"), available.set_index("match_id")
    train_ids = available.loc[(available.kickoff_utc < cutoff) & (available.availability_time < cutoff), "match_id"]
    holdout = core.loc[(core.kickoff_utc >= cutoff) & (core.kickoff_utc < end)].set_index("match_id").loc[:, list(TARGETS)]
    if len(holdout) != 2211: raise ValueError(f"Unexpected December core count: {len(holdout)}")
    print("Holdout [2/5] scanning feed1 event history", flush=True)
    event_counts, aggregation = aggregate_completed_events(str(ROOT / "data/feed1_events.parquet"), available)
    codes = select_event_codes(event_counts, pd.Index(train_ids), min_train_matches=500, max_codes=20)
    if not codes: raise ValueError("No eligible event codes")
    print(f"Holdout [3/5] fitting E005 and E006 components; codes={len(codes)}", flush=True)
    base_columns = default_gbdt_feature_columns()
    event_features = build_lagged_event_profiles(available, event_counts, codes).set_index("match_id")
    event_by_id = base_by_id.join(event_features, how="left")
    targets = available_by_id.loc[train_ids, list(TARGETS)]
    params = {"learning_rate": 0.08, "max_iter": 120, "max_leaf_nodes": 15, "min_samples_leaf": 100, "l2_regularization": 1.0}
    base_models, _ = fit_poisson_gbdt_models(base_by_id.loc[train_ids].reset_index(), targets, feature_columns=base_columns, **params)
    event_columns = [*base_columns, *event_profile_feature_columns(codes)]
    event_models, _ = fit_poisson_gbdt_models(event_by_id.loc[train_ids].reset_index(), targets, feature_columns=event_columns, **params)
    print("Holdout [4/5] predicting December and calculating metrics", flush=True)
    base_pred = predict_poisson_gbdt_models(base_models, base_by_id.loc[holdout.index].reset_index(), feature_columns=base_columns)
    event_pred = predict_poisson_gbdt_models(event_models, event_by_id.loc[holdout.index].reset_index(), feature_columns=event_columns)
    prediction = (1.0 - selected_weight) * base_pred + selected_weight * event_pred
    metrics = count_metrics(holdout, prediction.loc[holdout.index])
    output_dir.mkdir(parents=True)
    prediction.rename(columns={"home_goals_90":"home_goals", "away_goals_90":"away_goals", "home_corners_90":"home_corners", "away_corners_90":"away_corners"}).reset_index().to_parquet(output_dir / "predictions.parquet", index=False)
    write_json(output_dir / "metrics.json", {"experiment_id":"E009", "holdout":"December 2025", "cutoff":"2025-12-01", "weight_e006":selected_weight, "metrics":metrics, "event_aggregation":aggregation, "vocabulary_size":len(codes), "runtime_seconds":round(time.perf_counter()-started, 3)})
    write_json(output_dir / "run_status.json", {"experiment_id":"E009", "status":"completed", "holdout":"December 2025", "metrics":"private; inspect only after model lock", "spring_read":False, "runtime_seconds":round(time.perf_counter()-started, 3)})
    print("Holdout [5/5] completed; inspect private run_status.json before opening metrics.", flush=True)

if __name__ == "__main__": raise SystemExit(main())
