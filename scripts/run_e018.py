"""Compare core/open training populations with frozen temporal models."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = str(min(16, os.cpu_count() or 1))
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

from src.availability import attach_fixed_result_availability
from src.canonical_matches import build_canonical_matches
from src.count_metrics import TARGETS, count_metrics
from src.domain_adaptation import core_fraction_weights, pooling_weights, population_shift, stable_sample
from src.poisson_gbdt import default_gbdt_feature_columns, fit_poisson_gbdt_models, predict_poisson_gbdt_models
from src.research_diagnostics import paired_macro_bootstrap
from src.team_elo import build_team_elo
from src.team_ewma import build_team_ewma
from src.temporal_features import build_point_in_time_features

CONFIG = json.loads((ROOT / "configs/e018.json").read_text())
MODEL = json.loads((ROOT / CONFIG["model_config"]).read_text())["model"]
FOLDS = json.loads((ROOT / CONFIG["folds_config"]).read_text())["folds"]


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def features(history):
    base = build_point_in_time_features(history).set_index("match_id")
    ewma = build_team_ewma(history, base, half_lives=(90,))[90]
    elo = build_team_elo(history)["elo_margin"]
    return base.loc[:, default_gbdt_feature_columns()].join(ewma).join(elo)


def register(result):
    path = ROOT / "experiments/experiment_log.csv"
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    if any(r["experiment_id"] == "E018" for r in rows):
        raise ValueError("E018 already registered")
    best = result["best"]
    row = dict.fromkeys(fields, "")
    row.update(experiment_id="E018", hypothesis_id="H16",
               status="completed" if any(result["screened"].values()) else "rejected",
               baseline_id="E018.open", data_version="EDA SHA256 verified E011",
               train_cutoff="fold-local availability", validation_folds="F1-F3",
               feature_set=f"E013; population adaptation; best={best}", model="poisson_gbdt",
               hyperparameters="EWMA90; weight shrinkage 50; pooling 500; delay=3h; seed=42", seed="42",
               fit_policy="fold-local frozen GBDT; availability-gated state",
               runtime_seconds=str(result["runtime_seconds"]), artifact="experiments/results/E018/run_status.json",
               notes=f"Screened: {result['screened']}; learning curves diagnostic")
    mapping = {"mae_home_goals": "MAE_home_goals_90", "mae_away_goals": "MAE_away_goals_90",
               "mae_home_corners": "MAE_home_corners_90", "mae_away_corners": "MAE_away_corners_90",
               "poisson_dev_home_goals": "deviance_home_goals_90", "poisson_dev_away_goals": "deviance_away_goals_90",
               "poisson_dev_home_corners": "deviance_home_corners_90", "poisson_dev_away_corners": "deviance_away_corners_90",
               "mae_total_goals": "MAE_total_goals", "mae_total_corners": "MAE_total_corners"}
    for col, metric in mapping.items():
        row[col] = str(sum(v[best][metric]["value"] for v in result["metrics"].values()) / len(FOLDS))
    rows.append(row)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    subprocess.run([sys.executable, "scripts/update_metrics_summary.py"], check=True)


def main():
    out = ROOT / "experiments/results/E018"
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Preserve existing experiment evidence")
    started = time.perf_counter()
    print("E018 loading development", flush=True)
    filters = [("kickoff_utc", "<", pd.Timestamp("2025-12-01"))]
    core = pd.read_parquet("data/core_matches.parquet", filters=filters)
    opened = pd.read_parquet("data/open_matches.parquet", filters=filters)
    available = attach_fixed_result_availability(build_canonical_matches(opened, core), delay_hours=3)
    del opened
    print("E018 building open histories", flush=True)
    open_features = features(available)
    print("E018 building core histories", flush=True)
    core_features = features(available.loc[available.is_core_match].copy())
    history = available.set_index("match_id")
    frames, metrics, audits = [], {}, {}
    for fold in FOLDS:
        fid = fold["id"]
        start, end = pd.Timestamp(fold["start"]), pd.Timestamp(fold["end"])
        ids = history.index[(history.kickoff_utc < start) & (history.availability_time < start)]
        core_ids = ids[history.loc[ids, "is_core_match"].to_numpy()]
        truth = core.loc[(core.kickoff_utc >= start) & (core.kickoff_utc < end)].set_index("match_id").loc[:, list(TARGETS)]
        assert not ids.intersection(truth.index).size
        assert set(truth.index).issubset(core_features.index)
        frame = truth.join(history.loc[truth.index, ["kickoff_utc", "league_id", "season_id"]])
        train = history.loc[ids]
        core_train = train.loc[train.is_core_match]
        league_n = core_train.groupby("league_id").size()
        frame["core_history_bucket"] = pd.cut(frame.league_id.map(league_n).fillna(0),
            [-1, 0, 99, float("inf")], labels=["unseen", "1-99", "100+"]).astype(str)
        corner_cov = train.groupby("league_id")["home_corners_90"].apply(lambda x: x.notna().mean())
        frame["coverage_bucket"] = pd.cut(frame.league_id.map(corner_cov),
            [-1, .5, .8, 1.01], labels=["<=50%", "50-80%", ">80%"]).astype("object").fillna("unseen")
        weights, weight_audit = core_fraction_weights(train)
        audits[fid] = {"population": population_shift(train), "weights": weight_audit, "fits": {}}
        metrics[fid] = {}
        predictions = {}
        samples = {"open": ids, "core_open": core_ids, "core_core": core_ids, "weighted": ids,
                   "core_25": stable_sample(core_ids, .25), "core_50": stable_sample(core_ids, .5)}
        for name, sample in samples.items():
            f = core_features if name == "core_core" else open_features
            cols = list(f.columns)
            tick = time.perf_counter()
            print("E018", fid, name, "n", len(sample), flush=True)
            models, fitted = fit_poisson_gbdt_models(f.loc[sample].reset_index(),
                history.loc[sample, list(TARGETS)], feature_columns=cols,
                sample_weights=weights if name == "weighted" else None, **MODEL)
            pred = predict_poisson_gbdt_models(models, f.loc[truth.index].reset_index(), feature_columns=fitted).loc[truth.index]
            predictions[name] = pred
            audits[fid]["fits"][name] = {"n": len(sample),
                "labels": {t: int(history.loc[sample, t].notna().sum()) for t in TARGETS},
                "seconds": round(time.perf_counter()-tick, 3)}
        blend = pooling_weights(history.loc[core_ids], history.loc[truth.index])
        predictions["pooled"] = predictions["core_open"] * blend + predictions["open"] * (1-blend)
        for name, pred in predictions.items():
            metrics[fid][name] = count_metrics(truth, pred)
            for t in TARGETS:
                frame[f"{name}__{t}"] = pred[t]
        # Verify the open control against the previously registered E013 replay.
        old = pd.read_parquet(ROOT / f"experiments/results/E013/{fid}.parquet")
        audits[fid]["e013_max_abs_prediction_difference"] = float(max(
            (predictions["open"][t] - old.loc[truth.index, f"elo_margin__{t}"]).abs().max() for t in TARGETS))
        frame.to_parquet(out / f"{fid}.parquet")
        save(out / f"{fid}_metrics.json", metrics[fid])
        frames.append(frame)
    bootstrap = {name: [paired_macro_bootstrap(frames, base="open", candidate=name, block_days=d)
                         for d in (7,14,28)] for name in CONFIG["variants"] if name != "open"}
    guards = {name: [{"fold": fid, "metric": k, "ratio": v["value"]/m["open"][k]["value"]}
                     for fid,m in metrics.items() for k,v in m[name].items()
                     if v["value"]/m["open"][k]["value"] > 1.05] for name in bootstrap}
    screened = {name: bool(name not in ("core_25", "core_50") and not guards[name]
                          and b[0]["score"] <= .9975 and sum(s < 1 for s in b[0]["fold_scores"]) >= 2
                          and b[0]["ci95"][1] < 1) for name,b in bootstrap.items()}
    eligible = [n for n in bootstrap if n not in ("core_25", "core_50")]
    best = min(eligible, key=lambda n: bootstrap[n][0]["score"])
    result = {"experiment_id": "E018", "status": "completed", "best": best, "screened": screened,
              "bootstrap": bootstrap, "guardrails": guards, "metrics": metrics, "audits": audits,
              "runtime_seconds": round(time.perf_counter()-started, 3),
              "spring_evaluated": False, "december_evaluated": False}
    save(out / "run_status.json", result)
    from summarize_e018 import summarize
    summarize(frames, out)
    register(result)
    print("E018 completed", best, screened, flush=True)


if __name__ == "__main__":
    main()
