"""Evaluate availability-gated match context against E013."""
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
import pandas as pd

from src.availability import attach_fixed_result_availability
from src.canonical_matches import build_canonical_matches
from src.count_metrics import TARGETS, count_metrics
from src.match_context import build_match_context
from src.context_strength import build_context_strength
from src.poisson_gbdt import default_gbdt_feature_columns, fit_poisson_gbdt_models, predict_poisson_gbdt_models
from src.research_diagnostics import paired_macro_bootstrap
from src.team_elo import build_team_elo
from src.team_ewma import build_team_ewma
from src.temporal_features import build_point_in_time_features

CONFIG = json.loads((ROOT / "configs/e017b.json").read_text())
MODEL = json.loads((ROOT / CONFIG["model_config"]).read_text())["model"]
FOLDS = json.loads((ROOT / CONFIG["folds_config"]).read_text())["folds"]


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def register(result):
    path = ROOT / "experiments/experiment_log.csv"
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    if any(r["experiment_id"] == "E017B" for r in rows):
        raise ValueError("E017B already registered")
    best = result["best"]
    row = dict.fromkeys(fields, "")
    row.update(experiment_id="E017B", hypothesis_id="H15",
               status="completed" if any(v for k,v in result["screened"].items() if k != "round_scenario") else "rejected",
               baseline_id="E013.elo_margin", data_version="EDA SHA256 verified E011",
               train_cutoff="fold-local availability", validation_folds="F1-F3",
               feature_set=f"E013 + season + context strength; best={best}", model="poisson_gbdt",
               hyperparameters="EWMA90; season shrinkage 5; opposition 90d; delay=3h; seed=42", seed="42",
               fit_policy="fold-local frozen GBDT; availability-gated state",
               runtime_seconds=str(result["runtime_seconds"]), artifact="experiments/results/E017B/run_status.json",
               notes=f"Screened: {result['screened']}")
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
    out = ROOT / "experiments/results/E017B"
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Preserve existing experiment evidence")
    started = time.perf_counter()
    print("E017B loading development", flush=True)
    filters = [("kickoff_utc", "<", pd.Timestamp("2025-12-01"))]
    core = pd.read_parquet("data/core_matches.parquet", filters=filters)
    opened = pd.read_parquet("data/open_matches.parquet", filters=filters)
    available = attach_fixed_result_availability(build_canonical_matches(opened, core), delay_hours=3)
    del opened
    print("E017B building base and rating histories", flush=True)
    base = build_point_in_time_features(available).set_index("match_id")
    ewma = build_team_ewma(available, base, half_lives=(90,))[90]
    elo = build_team_elo(available)["elo_margin"]
    base = base.loc[:, default_gbdt_feature_columns()].join(ewma).join(elo)
    print("E017B building match context", flush=True)
    context = build_match_context(available)
    strength = build_context_strength(available, context["season"])
    season = context["season"]
    blocks = {"rank": season.join(strength["rank"]),
              "opposition": season.join(strength["opposition"]),
              "strength": season.join(strength["rank"]).join(strength["opposition"]),
              "round_scenario": season.join(available.set_index("match_id")[["round"]].rename(columns={"round":"ctx_round"}))}
    history_counts = context["calendar"][["ctx_home_matches", "ctx_away_matches"]]
    history = available.set_index("match_id")
    frames, metrics = [], {}
    for fold in FOLDS:
        fid = fold["id"]
        start, end = pd.Timestamp(fold["start"]), pd.Timestamp(fold["end"])
        ids = history.index[(history.kickoff_utc < start) & (history.availability_time < start)]
        truth = core.loc[(core.kickoff_utc >= start) & (core.kickoff_utc < end)].set_index("match_id").loc[:, list(TARGETS)]
        assert not ids.intersection(truth.index).size
        frame = truth.join(history.loc[truth.index, ["kickoff_utc", "league_id", "season_id"]])
        old = pd.read_parquet(ROOT / f"experiments/results/E013/{fid}.parquet")
        assert old.loc[truth.index, list(TARGETS)].equals(truth)
        control = old.loc[truth.index, [f"elo_margin__{t}" for t in TARGETS]].rename(
            columns={f"elo_margin__{t}": t for t in TARGETS})
        season_old = pd.read_parquet(ROOT / f"experiments/results/E017/{fid}.parquet")
        season_pred = season_old.loc[truth.index, [f"season__{t}" for t in TARGETS]].rename(
            columns={f"season__{t}": t for t in TARGETS})
        metrics[fid] = {"control": count_metrics(truth, control), "season": count_metrics(truth, season_pred)}
        for t in TARGETS:
            frame[f"season__{t}"] = season_pred[t]
        counts = history_counts.loc[truth.index].min(axis=1)
        frame["history_bucket"] = pd.cut(counts, [-1, 2, 9, float("inf")], labels=["0-2", "3-9", "10+"]).astype(str)
        league_cov = history.loc[ids].groupby("league_id")["home_corners_90"].apply(lambda x: x.notna().mean())
        cov = frame.league_id.map(league_cov)
        frame["coverage_bucket"] = pd.cut(cov, [-1, .5, .8, 1.01], labels=["<=50%", "50-80%", ">80%"]).astype("object").fillna("unseen")
        for t in TARGETS:
            frame[f"control__{t}"] = control[t]
        for name in CONFIG["blocks"]:
            extra = blocks[name]
            cols = [*base.columns, *extra.columns]
            def matrix(index):
                return base.loc[index].join(extra.loc[index]).reset_index()
            print("E017B", fid, "fit", name, "train", len(ids), flush=True)
            models, fitted = fit_poisson_gbdt_models(matrix(ids), history.loc[ids, list(TARGETS)],
                                                     feature_columns=cols, **MODEL)
            pred = predict_poisson_gbdt_models(models, matrix(truth.index), feature_columns=fitted).loc[truth.index]
            metrics[fid][name] = count_metrics(truth, pred)
            for t in TARGETS:
                frame[f"{name}__{t}"] = pred[t]
        frame.to_parquet(out / f"{fid}.parquet")
        save(out / f"{fid}_metrics.json", metrics[fid])
        frames.append(frame)
    bootstrap = {name: [paired_macro_bootstrap(frames, base="control", candidate=name, block_days=d)
                        for d in (7, 14, 28)] for name in CONFIG["blocks"]}
    guards = {name: [{"fold": fid, "metric": k, "ratio": v["value"] / m["control"][k]["value"]}
                     for fid, m in metrics.items() for k, v in m[name].items()
                     if v["value"] / m["control"][k]["value"] > 1.05] for name in bootstrap}
    screened = {name: bool(not guards[name] and b[0]["score"] <= .9975
                            and sum(s < 1 for s in b[0]["fold_scores"]) >= 2
                            and b[0]["ci95"][1] < 1) for name, b in bootstrap.items()}
    incremental = {name: [paired_macro_bootstrap(frames, base="season", candidate=name, block_days=d)
                          for d in (7, 14, 28)] for name in CONFIG["blocks"]}
    screened = {name: bool(ok and incremental[name][0]["ci95"][1] < 1 and name != "round_scenario")
                for name, ok in screened.items()}
    best = min(bootstrap, key=lambda n: bootstrap[n][0]["score"])
    result = {"experiment_id": "E017B", "status": "completed", "best": best, "screened": screened,
              "bootstrap": bootstrap, "incremental_vs_season": incremental, "guardrails": guards, "metrics": metrics,
              "runtime_seconds": round(time.perf_counter() - started, 3), "availability_hours": 3,
              "spring_evaluated": False, "december_evaluated": False}
    save(out / "run_status.json", result)
    from summarize_e017b import summarize
    summarize(frames, out)
    register(result)
    print("E017B completed", best, screened, flush=True)


if __name__ == "__main__":
    main()
