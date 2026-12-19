"""Nested temporal evaluation of team EWMA features against expanding GBDT."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ[key] = str(min(4, os.cpu_count() or 1))
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from src.availability import attach_fixed_result_availability, released_labels
from src.canonical_matches import build_canonical_matches
from src.count_metrics import TARGETS, count_metrics
from src.poisson_gbdt import default_gbdt_feature_columns, fit_poisson_gbdt_models, predict_poisson_gbdt_models
from src.research_diagnostics import paired_macro_bootstrap, diagnose_fold
from src.team_ewma import build_team_ewma
from src.temporal_features import build_point_in_time_features

OUT = ROOT / "experiments/results/E012R01"
CONFIG = json.loads((ROOT / "configs/e011_protocol.json").read_text())
FOLDS = json.loads((ROOT / CONFIG["folds_config"]).read_text())["folds"]
MODEL = CONFIG["model"]
HALVES = (30, 90, 365)


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def score(candidate, base):
    if set(candidate) != set(base):
        raise ValueError("Metric sets differ")
    for k in base:
        if candidate[k]["ids_sha256"] != base[k]["ids_sha256"] or base[k]["value"] <= 0:
            raise ValueError("Incompatible metric masks or zero reference")
    return float(np.mean([candidate[k]["value"] / base[k]["value"] for k in base]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delay", type=int, default=3, choices=(3, 24))
    args = parser.parse_args()
    out = OUT if args.delay == 3 else ROOT / "experiments/results/E012S24R01"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "run_status.json").exists():
        raise FileExistsError("Completed run exists; preserve evidence")
    started = time.perf_counter()
    print(f"E012R01 loading development, delay={args.delay}h", flush=True)
    filters = [("kickoff_utc", "<", pd.Timestamp("2025-12-01"))]
    core = pd.read_parquet("data/core_matches.parquet", filters=filters)
    opened = pd.read_parquet("data/open_matches.parquet", filters=filters)
    available = attach_fixed_result_availability(build_canonical_matches(opened, core), delay_hours=args.delay)
    del opened
    print("E012R01 building chronological base state", flush=True)
    base = build_point_in_time_features(available).set_index("match_id")
    history = available.set_index("match_id")
    print("E012R01 building availability-gated EWMA", flush=True)
    ewma = build_team_ewma(available, base, half_lives=HALVES)
    columns = default_gbdt_feature_columns()
    variants = {"control": None, **{f"ewma_{h}": h for h in HALVES}}

    def evaluate(start, end, choices, decision=None):
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        train_ids = history.index[(history.kickoff_utc < start) & (history.availability_time < start)]
        truth = core.loc[(core.kickoff_utc >= start) & (core.kickoff_utc < end)].set_index("match_id").loc[:, list(TARGETS)]
        if decision is not None:
            truth = released_labels(truth, history, decision)
        if train_ids.intersection(truth.index).size:
            raise ValueError("Train/evaluation overlap")
        targets = history.loc[train_ids, list(TARGETS)]
        results, preds = {}, {}
        for name in choices:
            print(f"E012R01 fit {start.date()} {name} train={len(train_ids)} eval={len(truth)}", flush=True)
            half = variants[name]
            cols = columns if half is None else [*columns, *ewma[half].columns]
            def matrix(ids):
                f = base.loc[ids, columns]
                return (f if half is None else f.join(ewma[half].loc[ids])).reset_index()
            models, fitted = fit_poisson_gbdt_models(matrix(train_ids), targets, feature_columns=cols, **MODEL)
            pred = predict_poisson_gbdt_models(models, matrix(truth.index), feature_columns=fitted).loc[truth.index]
            results[name] = count_metrics(truth, pred)
            preds[name] = pred
        return truth, results, preds

    outer_scores, selections, frames = [], {}, []
    for fold in FOLDS:
        fid = fold["id"]
        fold_file = out / f"{fid}_metrics.json"
        if fold_file.exists() and (out / f"{fid}.parquet").exists():
            stored = json.loads(fold_file.read_text())
            outer_scores.append(stored["score"])
            selections[fid] = stored["selected"]
            frames.append(pd.read_parquet(out / f"{fid}.parquet"))
            continue
        cutoff = pd.Timestamp(fold["start"])
        inner_scores = {name: [] for name in variants}
        for offset in (3, 2, 1):
            start = cutoff - pd.DateOffset(months=offset)
            end = cutoff - pd.DateOffset(months=offset-1)
            path = out / f"{fid}_inner_{offset}.json"
            if path.exists():
                metrics = json.loads(path.read_text())
            else:
                _, metrics, _ = evaluate(start, end, list(variants), cutoff)
                save(path, metrics)
            for name in variants:
                inner_scores[name].append(score(metrics[name], metrics["control"]))
        means = {name: float(np.mean(v)) for name,v in inner_scores.items()}
        best_score = min(means.values())
        tied = [name for name, value in means.items() if value <= best_score + 1e-6]
        chosen = min(tied, key=lambda n: (n != "control", -(variants[n] or 0)))
        print(f"E012R01 {fid} selected={chosen} inner={means}", flush=True)
        choices = ["control"] if chosen == "control" else ["control", chosen]
        truth, metrics, preds = evaluate(fold["start"], fold["end"], choices)
        selected_pred = preds[chosen]
        value = score(metrics[chosen], metrics["control"])
        frame = truth.join(history.loc[truth.index, ["kickoff_utc", "league_id", "season_id"]])
        for name, pred in (("control", preds["control"]), ("E012R01", selected_pred)):
            for t in TARGETS:
                frame[f"{name}__{t}"] = pred[t]
        frame.to_parquet(out / f"{fid}.parquet")
        save(fold_file, {"selected": chosen, "inner_scores": inner_scores, "inner_mean": means,
                         "metrics": metrics, "score": value})
        outer_scores.append(value); selections[fid] = chosen; frames.append(frame)
    bootstrap = [paired_macro_bootstrap(frames, base="control", candidate="E012R01", block_days=d) for d in (7,14,28)]
    guardrails = []
    for fold in FOLDS:
        m = json.loads((out / f"{fold['id']}_metrics.json").read_text())
        for key, base_metric in m["metrics"]["control"].items():
            ratio = m["metrics"][m["selected"]][key]["value"] / base_metric["value"]
            if ratio > 1.05:
                guardrails.append({"fold": fold["id"], "metric": key, "ratio": ratio})
    accepted = bool(np.mean(outer_scores) <= 0.9975 and sum(s < 1 for s in outer_scores) >= 2
                    and bootstrap[0]["ci95"][1] < 1 and not guardrails)
    result = {"experiment_id": "E012R01" if args.delay == 3 else "E012S24R01", "status": "completed",
              "delay_hours": args.delay, "selected": selections, "fold_scores": outer_scores,
              "score": float(np.mean(outer_scores)), "bootstrap": bootstrap, "guardrails": guardrails,
              "confirmation_gate": accepted, "runtime_seconds": round(time.perf_counter()-started, 3),
              "seed": 42, "spring_evaluated": False, "december_evaluated": False}
    save(out / "run_status.json", result)
    print("E012R01 finished", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
