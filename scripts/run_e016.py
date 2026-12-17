"""Evaluate lagged provider statistics against coverage and E013 controls."""
import argparse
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
from src.team_statistics import build_team_statistics
from src.temporal_features import build_point_in_time_features

CONFIG = json.loads((ROOT / "configs/e016.json").read_text())
MODEL = json.loads((ROOT / CONFIG["model_config"]).read_text())["model"]
FOLDS = json.loads((ROOT / CONFIG["folds_config"]).read_text())["folds"]


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def register(eid, result):
    path = ROOT / "experiments/experiment_log.csv"
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    if any(r["experiment_id"] == eid for r in rows):
        raise ValueError(f"{eid} already registered")
    best = result["best"]
    row = dict.fromkeys(fields, "")
    row.update(experiment_id=eid, hypothesis_id="H14", status="completed" if any(result["screened"].values()) else "rejected",
               baseline_id="E013.elo_margin", data_version="EDA SHA256 verified E011",
               train_cutoff="fold-local availability", validation_folds="F1-F3",
               feature_set=f"E013 + statistic histories; best={best}", model="poisson_gbdt",
               hyperparameters=f"EWMA90; shrinkage 10/50; delay={result['delay_hours']}h; seed=42", seed="42",
               fit_policy="fold-local frozen GBDT; availability-gated state",
               runtime_seconds=str(result["runtime_seconds"]), artifact=f"experiments/results/{eid}/run_status.json",
               notes=f"Screened vs E013 and coverage: {result['screened']}")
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delay", type=int, choices=(3,24), default=3)
    args = parser.parse_args()
    eid = "E016R1" if args.delay == 3 else "E016R1S24"
    out = ROOT / "experiments/results" / eid
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Preserve existing experiment evidence")
    started = time.perf_counter()
    print(eid, "loading development", flush=True)
    filters = [("kickoff_utc", "<", pd.Timestamp("2025-12-01"))]
    core = pd.read_parquet("data/core_matches.parquet", filters=filters)
    opened = pd.read_parquet("data/open_matches.parquet", filters=filters)
    available = attach_fixed_result_availability(build_canonical_matches(opened, core), delay_hours=args.delay)
    del opened
    print(eid, "building base and rating histories", flush=True)
    base = build_point_in_time_features(available).set_index("match_id")
    ewma = build_team_ewma(available, base, half_lives=(90,))[90]
    elo = build_team_elo(available)["elo_margin"]
    columns = default_gbdt_feature_columns()
    base = base.loc[:, columns].join(ewma).join(elo)
    print(eid, "building lagged statistics", flush=True)
    values, coverage = build_team_statistics(available, CONFIG["fields"],
        half_life_days=CONFIG["half_life_days"], team_shrinkage=CONFIG["team_shrinkage"],
        league_shrinkage=CONFIG["league_shrinkage"])
    history = available.set_index("match_id")
    frames, metrics, audit = [], {}, {}
    for fold in FOLDS:
        fid = fold["id"]
        start, end = pd.Timestamp(fold["start"]), pd.Timestamp(fold["end"])
        ids = history.index[(history.kickoff_utc < start) & (history.availability_time < start)]
        truth = core.loc[(core.kickoff_utc >= start) & (core.kickoff_utc < end)].set_index("match_id").loc[:, list(TARGETS)]
        assert not ids.intersection(truth.index).size
        frame = truth.join(history.loc[truth.index, ["kickoff_utc", "league_id", "season_id"]])
        audit[fid] = {"train_n": len(ids), "nonnull": {
            f: {side: int(history.loc[ids, f"{f}_{side}"].notna().sum()) for side in ("h","a")}
            for f in CONFIG["fields"]}}
        metrics[fid] = {}
        if args.delay == 3:
            old = pd.read_parquet(ROOT / f"experiments/results/E013/{fid}.parquet")
            control = old.loc[truth.index, [f"elo_margin__{t}" for t in TARGETS]].rename(
                columns={f"elo_margin__{t}": t for t in TARGETS})
        else:
            models, fitted = fit_poisson_gbdt_models(base.loc[ids].reset_index(), history.loc[ids, list(TARGETS)], feature_columns=list(base.columns), **MODEL)
            control = predict_poisson_gbdt_models(models, base.loc[truth.index].reset_index(), feature_columns=fitted).loc[truth.index]
        metrics[fid]["control"] = count_metrics(truth, control)
        for t in TARGETS:
            frame[f"control__{t}"] = control[t]
        for name, fields in CONFIG["blocks"].items():
            value_cols = [c for c in values if any(c.startswith(f"stat_{f}_") for f in fields)]
            def matrix(index):
                return base.loc[index].join(coverage.loc[index]).join(values.loc[index, value_cols]).reset_index()
            print(eid, fid, "fit", name, "train", len(ids), flush=True)
            train_matrix = matrix(ids)
            feature_columns = [c for c in train_matrix.columns if c != "match_id"]
            models, fitted = fit_poisson_gbdt_models(train_matrix, history.loc[ids, list(TARGETS)],
                                                     feature_columns=feature_columns, **MODEL)
            pred = predict_poisson_gbdt_models(models, matrix(truth.index), feature_columns=fitted).loc[truth.index]
            metrics[fid][name] = count_metrics(truth, pred)
            for t in TARGETS:
                frame[f"{name}__{t}"] = pred[t]
        frame.to_parquet(out / f"{fid}.parquet")
        save(out / f"{fid}_metrics.json", metrics[fid])
        frames.append(frame)
    bootstrap = {name: {ref: [paired_macro_bootstrap(frames, base=ref, candidate=name, block_days=d)
                              for d in (7,14,28)] for ref in ("control", "coverage")}
                 for name in CONFIG["blocks"] if name != "coverage"}
    screened = {}
    for name, comparisons in bootstrap.items():
        guards = []
        for ref, blocks in comparisons.items():
            b = blocks[0]
            guards.extend((fid, k, v["value"]/m[ref][k]["value"]) for fid,m in metrics.items()
                          for k,v in m[name].items() if v["value"]/m[ref][k]["value"] > 1.05)
        screened[name] = bool(not guards and all(b[0]["score"] <= .9975 and
            sum(s < 1 for s in b[0]["fold_scores"]) >= 2 and b[0]["ci95"][1] < 1 for b in comparisons.values()))
    best = min(bootstrap, key=lambda n: bootstrap[n]["control"][0]["score"])
    result = {"experiment_id": eid, "status": "completed", "delay_hours": args.delay, "best": best,
              "screened": screened, "bootstrap": bootstrap, "coverage_vs_control": [
                  paired_macro_bootstrap(frames, base="control", candidate="coverage", block_days=d) for d in (7,14,28)],
              "metrics": metrics, "train_coverage": audit, "runtime_seconds": round(time.perf_counter()-started, 3),
              "spring_evaluated": False, "december_evaluated": False}
    save(out / "run_status.json", result)
    register(eid, result)
    print(eid, "completed", best, screened, flush=True)


if __name__ == "__main__":
    main()
