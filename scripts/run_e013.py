"""Evaluate fixed opponent-adjusted Elo variants on development folds."""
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
from src.team_elo import build_team_elo
from src.team_ewma import build_team_ewma
from src.temporal_features import build_point_in_time_features

config = json.loads((ROOT / "configs/e013.json").read_text())
model = json.loads((ROOT / config["model_config"]).read_text())["model"]
folds = json.loads((ROOT / config["folds_config"]).read_text())["folds"]
out = ROOT / "experiments/results/E013"
out.mkdir(parents=True, exist_ok=True)
if any(out.iterdir()):
    raise FileExistsError("Preserve existing E013 evidence")
started = time.perf_counter()
print("E013 loading development", flush=True)
filters = [("kickoff_utc", "<", pd.Timestamp("2025-12-01"))]
core = pd.read_parquet("data/core_matches.parquet", filters=filters)
opened = pd.read_parquet("data/open_matches.parquet", filters=filters)
available = attach_fixed_result_availability(build_canonical_matches(opened, core), delay_hours=config["availability_hours"])
del opened
print("E013 building chronological features", flush=True)
base = build_point_in_time_features(available).set_index("match_id")
ewma = build_team_ewma(available, base, half_lives=(90,))[90]
elo = build_team_elo(available, **config["elo"])
columns = default_gbdt_feature_columns()
base = base.loc[:, columns].join(ewma)
history = available.set_index("match_id")
variants = {"control": [], "elo_result": ["elo_result"], "elo_margin": ["elo_margin"],
            "both": ["elo_result", "elo_margin"]}
for name in elo:
    base = base.join(elo[name])
frames, scores = [], {}
for fold in folds:
    fid = fold["id"]
    start, end = pd.Timestamp(fold["start"]), pd.Timestamp(fold["end"])
    ids = history.index[(history.kickoff_utc < start) & (history.availability_time < start)]
    truth = core.loc[(core.kickoff_utc >= start) & (core.kickoff_utc < end)].set_index("match_id").loc[:, list(TARGETS)]
    assert not ids.intersection(truth.index).size
    frame = truth.join(history.loc[truth.index, ["kickoff_utc", "league_id", "season_id"]])
    scores[fid] = {}
    for variant, groups in variants.items():
        cols = [*columns, *ewma.columns, *[c for group in groups for c in elo[group].columns]]
        print(f"E013 {fid} fit {variant} train={len(ids)}", flush=True)
        models, fitted = fit_poisson_gbdt_models(base.loc[ids, cols].reset_index(),
            history.loc[ids, list(TARGETS)], feature_columns=cols, **model)
        pred = predict_poisson_gbdt_models(models, base.loc[truth.index, cols].reset_index(),
                                          feature_columns=fitted).loc[truth.index]
        scores[fid][variant] = count_metrics(truth, pred)
        for t in TARGETS:
            frame[f"{variant}__{t}"] = pred[t]
    frame.to_parquet(out / f"{fid}.parquet")
    (out / f"{fid}_metrics.json").write_text(json.dumps(scores[fid], indent=2, allow_nan=False) + "\n")
    frames.append(frame)
bootstrap = {name: [paired_macro_bootstrap(frames, base="control", candidate=name, block_days=d)
                    for d in (7, 14, 28)] for name in variants if name != "control"}
guardrails = {}
for name in bootstrap:
    guardrails[name] = [{"fold": fid, "metric": k, "ratio": v["value"] / scores[fid]["control"][k]["value"]}
        for fid, values in scores.items() for k,v in values[name].items()
        if v["value"] / values["control"][k]["value"] > 1.05]
screened = {name: bool(values[0]["score"] <= .9975 and sum(s < 1 for s in values[0]["fold_scores"]) >= 2
                  and values[0]["ci95"][1] < 1 and not guardrails[name]) for name,values in bootstrap.items()}
result = {"experiment_id": "E013", "status": "completed", "bootstrap": bootstrap, "screened": screened,
          "guardrails": guardrails, "runtime_seconds": round(time.perf_counter()-started, 3),
          "seed": 42, "availability_hours": 3, "spring_evaluated": False, "december_evaluated": False}
(out / "run_status.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
print("E013 completed", json.dumps(screened), flush=True)
