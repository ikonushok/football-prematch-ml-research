"""Evaluate joint attack/defence Poisson models on fixed development folds."""
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

from src.availability import attach_fixed_result_availability
from src.canonical_matches import build_canonical_matches
from src.count_metrics import TARGETS, count_metrics
from src.research_diagnostics import paired_macro_bootstrap
from src.structural_poisson import fit_structural_counts, predict_structural_counts
import csv
import subprocess


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def register(result, out, *, status="completed", notes=""):
    path = ROOT / "experiments/experiment_log.csv"
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    if any(r["experiment_id"] == "E014R1" for r in rows):
        raise ValueError("E014R1 already registered")
    row = dict.fromkeys(fields, "")
    row.update(experiment_id="E014R1", hypothesis_id="H02_H13", status=status,
               baseline_id="E013.elo_margin", data_version="EDA SHA256 verified E011",
               train_cutoff="fold-local availability", validation_folds="F1-F3",
               feature_set="joint team attack/defence; league and season",
               model="penalized_poisson", hyperparameters=f"ridge=20; variant={result.get('selected', '')}",
               seed="42", fit_policy="one frozen fit per family and fold", artifact="experiments/results/E014R1/run_status.json",
               runtime_seconds=str(result.get("runtime_seconds", "")), notes=notes)
    selected = result.get("selected")
    if selected:
        mapping = {"mae_home_goals": "MAE_home_goals_90", "mae_away_goals": "MAE_away_goals_90",
                   "mae_home_corners": "MAE_home_corners_90", "mae_away_corners": "MAE_away_corners_90",
                   "poisson_dev_home_goals": "deviance_home_goals_90", "poisson_dev_away_goals": "deviance_away_goals_90",
                   "poisson_dev_home_corners": "deviance_home_corners_90", "poisson_dev_away_corners": "deviance_away_corners_90",
                   "mae_total_goals": "MAE_total_goals", "mae_total_corners": "MAE_total_corners"}
        for col, metric in mapping.items():
            row[col] = str(sum(v[selected][metric]["value"] for v in result["metrics"].values()) / 3)
    rows.append(row)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    subprocess.run([sys.executable, "scripts/update_metrics_summary.py"], check=True)


def main():
    config = json.loads((ROOT / "configs/e014.json").read_text())
    folds = json.loads((ROOT / config["folds_config"]).read_text())["folds"]
    out = ROOT / "experiments/results/E014R1"
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Preserve existing E014R1 evidence")
    started = time.perf_counter()
    print("E014R1 loading development", flush=True)
    filters = [("kickoff_utc", "<", pd.Timestamp("2025-12-01"))]
    core = pd.read_parquet("data/core_matches.parquet", filters=filters)
    opened = pd.read_parquet("data/open_matches.parquet", filters=filters)
    available = attach_fixed_result_availability(build_canonical_matches(opened, core), delay_hours=config["availability_hours"])
    del opened
    history = available.set_index("match_id")
    frames, metrics, diagnostics = [], {}, {}
    for fold in folds:
        fid = fold["id"]
        start, end = pd.Timestamp(fold["start"]), pd.Timestamp(fold["end"])
        train = available.loc[(available.kickoff_utc < start) & (available.availability_time < start)]
        truth = core.loc[(core.kickoff_utc >= start) & (core.kickoff_utc < end)].set_index("match_id").loc[:, list(TARGETS)]
        assert not pd.Index(train.match_id).intersection(truth.index).size
        frame = truth.join(history.loc[truth.index, ["kickoff_utc", "league_id", "season_id"]])
        old = pd.read_parquet(ROOT / f"experiments/results/E011/{fid}.parquet")
        recent = pd.read_parquet(ROOT / f"experiments/results/E013/{fid}.parquet")
        for name, source, prefix in (("E003", old, "E003"), ("E013", recent, "elo_margin")):
            pred = source.loc[truth.index, [f"{prefix}__{t}" for t in TARGETS]].rename(
                columns={f"{prefix}__{t}": t for t in TARGETS})
            for t in TARGETS:
                frame[f"{name}__{t}"] = pred[t]
        metrics[fid] = {}
        diagnostics[fid] = {}
        for variant, half in config["variants"].items():
            print(f"E014R1 {fid} fit {variant} n={len(train)}", flush=True)
            weights = None
            if half is not None:
                age = (start - train.kickoff_utc).dt.total_seconds().to_numpy() / 86400
                weights = np.exp(-np.log(2) * age / half)
            models = fit_structural_counts(train, weights=weights, ridge=config["ridge"], max_iter=config["max_iter"])
            pred = predict_structural_counts(models, history.loc[truth.index].reset_index()).loc[truth.index]
            metrics[fid][variant] = count_metrics(truth, pred)
            diagnostics[fid][variant] = {m.family_: m.diagnostics_ for m in models}
            for t in TARGETS:
                frame[f"{variant}__{t}"] = pred[t]
        for name in ("E003", "E013"):
            pred = frame[[f"{name}__{t}" for t in TARGETS]].rename(columns={f"{name}__{t}": t for t in TARGETS})
            metrics[fid][name] = count_metrics(truth, pred)
        frame.to_parquet(out / f"{fid}.parquet")
        write_json(out / f"{fid}_metrics.json", metrics[fid])
        frames.append(frame)
    bootstrap = {name: {ref: [paired_macro_bootstrap(frames, base=ref, candidate=name, block_days=d)
                             for d in (7,14,28)] for ref in ("E003", "E013")}
                 for name in config["variants"]}
    guardrails, screened = {}, {}
    for name in config["variants"]:
        guardrails[name] = [{"fold": fid, "metric": k, "ratio": v["value"]/m["E013"][k]["value"]}
                            for fid,m in metrics.items() for k,v in m[name].items()
                            if v["value"]/m["E013"][k]["value"] > 1.05]
        b = bootstrap[name]["E013"][0]
        screened[name] = bool(b["score"] <= .9975 and sum(x < 1 for x in b["fold_scores"]) >= 2
                              and b["ci95"][1] < 1 and not guardrails[name])
    selected = min(config["variants"], key=lambda n: bootstrap[n]["E013"][0]["score"])
    result = {"experiment_id": "E014R1", "status": "completed", "selected": selected,
              "screened": screened, "guardrails": guardrails, "bootstrap": bootstrap,
              "metrics": metrics, "optimizer": diagnostics, "selection_status": "completed" if any(screened.values()) else "rejected", "seed": 42,
              "runtime_seconds": round(time.perf_counter()-started, 3),
              "spring_evaluated": False, "december_evaluated": False}
    write_json(out / "run_status.json", result)
    register(result, out, status=result["selection_status"], notes=f"Exploratory; best={selected}; screened={screened}.")
    print("E014R1 completed", selected, screened, flush=True)


if __name__ == "__main__":
    main()
