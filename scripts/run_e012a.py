"""Isolate recency from shrinkage using the E012 outer predictions."""
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = str(min(16, os.cpu_count() or 1))
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
import pandas as pd

from src.availability import attach_fixed_result_availability
from src.canonical_matches import build_canonical_matches
from src.count_metrics import TARGETS, count_metrics
from src.poisson_gbdt import default_gbdt_feature_columns, fit_poisson_gbdt_models, predict_poisson_gbdt_models
from src.research_diagnostics import paired_macro_bootstrap
from src.team_shrinkage import expanding_team_rates
from src.temporal_features import build_point_in_time_features

config = json.loads((ROOT / "configs/e012a.json").read_text())
model = json.loads((ROOT / config["model_config"]).read_text())["model"]
folds = json.loads((ROOT / config["folds_config"]).read_text())["folds"]
out = ROOT / "experiments/results/E012A"
out.mkdir(parents=True, exist_ok=True)
if any(out.iterdir()):
    raise FileExistsError("Preserve existing E012A evidence")
started = time.perf_counter()
print("E012A loading development", flush=True)
filters = [("kickoff_utc", "<", pd.Timestamp("2025-12-01"))]
core = pd.read_parquet("data/core_matches.parquet", filters=filters)
opened = pd.read_parquet("data/open_matches.parquet", filters=filters)
available = attach_fixed_result_availability(build_canonical_matches(opened, core), delay_hours=3)
del opened
print("E012A building point-in-time state", flush=True)
base = build_point_in_time_features(available).set_index("match_id")
extra = expanding_team_rates(base, shrinkage=config["shrinkage"])
columns = default_gbdt_feature_columns()
history = available.set_index("match_id")
frames, scores = [], {}
for fold in folds:
    fid = fold["id"]
    start, end = pd.Timestamp(fold["start"]), pd.Timestamp(fold["end"])
    ids = history.index[(history.kickoff_utc < start) & (history.availability_time < start)]
    truth = core.loc[(core.kickoff_utc >= start) & (core.kickoff_utc < end)].set_index("match_id").loc[:, list(TARGETS)]
    assert not ids.intersection(truth.index).size
    def matrix(index):
        return base.loc[index, columns].join(extra.loc[index]).reset_index()
    print(f"E012A {fid} fit train={len(ids)}", flush=True)
    models, cols = fit_poisson_gbdt_models(matrix(ids), history.loc[ids, list(TARGETS)],
                                           feature_columns=[*columns, *extra.columns], **model)
    pred = predict_poisson_gbdt_models(models, matrix(truth.index), feature_columns=cols).loc[truth.index]
    previous = pd.read_parquet(ROOT / f"experiments/results/E012/{fid}.parquet")
    assert previous.index.equals(truth.index)
    frame = previous.copy()
    for t in TARGETS:
        frame[f"E012A__{t}"] = pred[t]
    def extract(name):
        return frame[[f"{name}__{t}" for t in TARGETS]].rename(columns={f"{name}__{t}": t for t in TARGETS})
    scores[fid] = {name: count_metrics(truth, extract(name)) for name in ("control", "E012", "E012A")}
    frame.to_parquet(out / f"{fid}.parquet")
    frames.append(frame)
bootstrap = {}
for baseline, candidate in (("control", "E012A"), ("E012A", "E012")):
    bootstrap[f"{candidate}_vs_{baseline}"] = [
        paired_macro_bootstrap(frames, base=baseline, candidate=candidate, block_days=d) for d in (7, 14, 28)]
result = {"experiment_id": "E012A", "status": "completed", "scores": scores, "bootstrap": bootstrap,
          "runtime_seconds": round(time.perf_counter()-started, 3), "delay_hours": 3,
          "seed": 42, "spring_evaluated": False, "december_evaluated": False}
(out / "run_status.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
print("E012A completed", json.dumps(bootstrap), flush=True)
