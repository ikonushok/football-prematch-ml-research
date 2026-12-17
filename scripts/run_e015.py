"""Evaluate score-driven states as GBDT features and direct Poisson means."""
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
from src.poisson_gbdt import default_gbdt_feature_columns, fit_poisson_gbdt_models, predict_poisson_gbdt_models
from src.research_diagnostics import paired_macro_bootstrap
from src.team_elo import build_team_elo
from src.team_ewma import build_team_ewma
from src.team_score_state import build_score_states
from src.temporal_features import build_point_in_time_features

CONFIG = json.loads((ROOT / "configs/e015.json").read_text())
MODEL = json.loads((ROOT / CONFIG["model_config"]).read_text())["model"]
FOLDS = json.loads((ROOT / CONFIG["folds_config"]).read_text())["folds"]
OUT = ROOT / "experiments/results/E015R1"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def register(result):
    path = ROOT / "experiments/experiment_log.csv"
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    if any(r["experiment_id"] == "E015R1" for r in rows):
        raise ValueError("E015R1 already registered")
    row = dict.fromkeys(fields, "")
    chosen = result["best"]
    row.update(experiment_id="E015R1", hypothesis_id="H02_H09_H13",
               status="completed" if any(result["screened"].values()) else "rejected",
               baseline_id="E013.elo_margin", data_version="EDA SHA256 verified E011",
               train_cutoff="fold-local availability", validation_folds="F1-F3",
               feature_set="E013 + score-driven attack/defence", model="poisson_gbdt",
               hyperparameters=f"best={chosen}; fixed steps; seed=42", seed="42",
               fit_policy="fold-local frozen GBDT; deterministic score state updates",
               runtime_seconds=str(result["runtime_seconds"]), artifact="experiments/results/E015R1/run_status.json",
               notes=f"Exploratory; screened={result['screened']}.")
    mapping = {"mae_home_goals": "MAE_home_goals_90", "mae_away_goals": "MAE_away_goals_90",
               "mae_home_corners": "MAE_home_corners_90", "mae_away_corners": "MAE_away_corners_90",
               "poisson_dev_home_goals": "deviance_home_goals_90", "poisson_dev_away_goals": "deviance_away_goals_90",
               "poisson_dev_home_corners": "deviance_home_corners_90", "poisson_dev_away_corners": "deviance_away_corners_90",
               "mae_total_goals": "MAE_total_goals", "mae_total_corners": "MAE_total_corners"}
    for column, metric in mapping.items():
        row[column] = str(sum(v[chosen][metric]["value"] for v in result["metrics"].values()) / len(FOLDS))
    rows.append(row)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    subprocess.run([sys.executable, "scripts/update_metrics_summary.py"], check=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if any(OUT.iterdir()):
        raise FileExistsError("Preserve existing E015R1 evidence")
    started = time.perf_counter()
    print("E015R1 loading development", flush=True)
    filters = [("kickoff_utc", "<", pd.Timestamp("2025-12-01"))]
    core = pd.read_parquet("data/core_matches.parquet", filters=filters)
    opened = pd.read_parquet("data/open_matches.parquet", filters=filters)
    available = attach_fixed_result_availability(build_canonical_matches(opened, core), delay_hours=CONFIG["availability_hours"])
    del opened
    print("E015R1 building point-in-time base", flush=True)
    base = build_point_in_time_features(available).set_index("match_id")
    ewma = build_team_ewma(available, base, half_lives=(90,))[90]
    elo = build_team_elo(available)["elo_margin"]
    columns = default_gbdt_feature_columns()
    base = base.loc[:, columns]
    print("E015R1 building score-driven states", flush=True)
    states, direct = {}, {}
    for name, params in CONFIG["variants"].items():
        states[name], direct[name] = build_score_states(available, base, **params)
        print(f"E015R1 state {name} ready", flush=True)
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
        structural = pd.read_parquet(ROOT / f"experiments/results/E014R1/{fid}.parquet")
        for t in TARGETS:
            frame[f"control__{t}"] = old.loc[truth.index, f"elo_margin__{t}"]
            frame[f"structural__{t}"] = structural.loc[truth.index, f"decay_365__{t}"]
        metrics[fid] = {}
        for name, state in states.items():
            cols = [*columns, *ewma.columns, *elo.columns, *state.columns]
            def matrix(index):
                return base.loc[index, columns].join(ewma.loc[index]).join(elo.loc[index]).join(state.loc[index]).reset_index()
            print(f"E015R1 {fid} fit {name} n={len(ids)}", flush=True)
            models, fitted = fit_poisson_gbdt_models(matrix(ids), history.loc[ids, list(TARGETS)],
                                                     feature_columns=cols, **MODEL)
            pred = predict_poisson_gbdt_models(models, matrix(truth.index), feature_columns=fitted).loc[truth.index]
            for t in TARGETS:
                frame[f"{name}__{t}"] = pred[t]
                frame[f"direct_{name}__{t}"] = direct[name].loc[truth.index, t]
            metrics[fid][name] = count_metrics(truth, pred)
            metrics[fid][f"direct_{name}"] = count_metrics(truth, direct[name].loc[truth.index])
        for name in ("control", "structural"):
            p = frame[[f"{name}__{t}" for t in TARGETS]].rename(columns={f"{name}__{t}": t for t in TARGETS})
            metrics[fid][name] = count_metrics(truth, p)
        frame.to_parquet(OUT / f"{fid}.parquet")
        write_json(OUT / f"{fid}_metrics.json", metrics[fid])
        frames.append(frame)
    bootstrap = {name: [paired_macro_bootstrap(frames, base="control", candidate=name, block_days=d)
                         for d in (7,14,28)] for name in states}
    direct_bootstrap = {name: [paired_macro_bootstrap(frames, base="structural", candidate=f"direct_{name}", block_days=d)
                                for d in (7,14,28)] for name in states}
    guardrails, screened = {}, {}
    for name in states:
        guardrails[name] = [{"fold": fid, "metric": k, "ratio": v["value"]/m["control"][k]["value"]}
                            for fid,m in metrics.items() for k,v in m[name].items()
                            if v["value"]/m["control"][k]["value"] > 1.05]
        b = bootstrap[name][0]
        screened[name] = bool(b["score"] <= .9975 and sum(x < 1 for x in b["fold_scores"]) >= 2
                              and b["ci95"][1] < 1 and not guardrails[name])
    best = min(states, key=lambda n: bootstrap[n][0]["score"])
    result = {"experiment_id": "E015R1", "status": "completed", "best": best, "screened": screened,
              "guardrails": guardrails, "bootstrap": bootstrap, "direct_vs_structural": direct_bootstrap,
              "metrics": metrics, "runtime_seconds": round(time.perf_counter()-started, 3),
              "spring_evaluated": False, "december_evaluated": False}
    write_json(OUT / "run_status.json", result)
    register(result)
    print("E015R1 completed", best, screened, flush=True)


if __name__ == "__main__":
    main()
