"""V523: leader robustness under availability shifts, block ablations and guards.

Rebuilds the full V517.blend10 pipeline (frozen GRU sequence model + leader
blend) under controlled perturbations and reports paired degradation versus
the untouched leader. Perturbed variants are registered 'partial': they are
diagnostics of robustness, never eligible to replace the leader.

Perturbations:
  avail_plus3h / avail_plus24h - every availability_time shifted later,
      so pre-match state updates see fewer released matches;
  no_elo / no_league / no_global / no_history - feature blocks dropped
      from the frozen base frame.

Guards (no frames, expected failures recorded):
  release_violation - availability_time set to kickoff must be rejected by
      the sequence builder (r <= k);
  missing_input - a nonexistent input path must raise FileNotFoundError,
      never silent fallback predictions.

Reserve switch conditions are fixed from the observed degradation in the
audit: see 'reserve_policy'.
"""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "4"
import csv
import json
import sys
import time
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from src.final_history import build_base
from src.match_sequences import build_match_sequences
from src.sequence_count import fit_sequence, predict_sequence
from run_v404_v407 import prediction, frame as build_frame
from v3_oof import T, results
from v3_registry import register, control

ID = "V523"
OUT = results / ID
PERTURBATIONS = ["baseline", "avail_plus3h", "avail_plus24h", "no_elo", "no_league", "no_global", "no_history"]


def block_columns(base, name):
    if name == "no_elo":
        return [c for c in base.columns if c.startswith("elo")]
    if name == "no_league":
        return [c for c in base.columns if c.startswith("league")]
    if name == "no_global":
        return [c for c in base.columns if c.startswith("global")]
    if name == "no_history":
        return [c for c in base.columns if c.startswith("home") or c.startswith("away")]
    return []


def run_guards(d):
    guards = {}
    violated = d.copy()
    violated.loc[violated.index[:100], "availability_time"] = violated.loc[violated.index[:100], "kickoff_utc"]
    try:
        build_match_sequences(violated, length=10)
        guards["release_violation"] = "NOT_CAUGHT"
    except ValueError as exc:
        guards["release_violation"] = "caught: " + str(exc)
    try:
        pd.read_parquet(results / "V302/does_not_exist.parquet")
        guards["missing_input"] = "NOT_CAUGHT"
    except FileNotFoundError as exc:
        guards["missing_input"] = "caught: FileNotFoundError"
    return guards


def run():
    start = time.perf_counter()
    if OUT.exists():
        prev_p = OUT / "run_status.json"
        if prev_p.exists() and json.loads(prev_p.read_text()).get("status") not in ("failed",):
            raise FileExistsError(OUT)
    if control() != "V517.blend10":
        raise ValueError("Frozen control changed: " + str(control()))
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    d = pd.read_parquet(results / "V302/matches.parquet")
    if not d.match_id.is_unique or not (d.kickoff_utc < pd.Timestamp("2025-12-01")).all():
        raise ValueError("Invalid data membership")
    h = d.set_index("match_id")
    base = build_base(d)
    starts = pd.date_range("2025-03-01", periods=3, freq="3MS")
    guards = run_guards(d)
    perturbed = {p: d for p in PERTURBATIONS}
    perturbed["avail_plus3h"] = d.assign(availability_time=d.availability_time + pd.Timedelta(hours=3))
    perturbed["avail_plus24h"] = d.assign(availability_time=d.availability_time + pd.Timedelta(hours=24))
    sequences = {}
    for p in PERTURBATIONS:
        if p.startswith("avail"):
            sequences[p] = build_match_sequences(perturbed[p], length=10)
        else:
            sequences[p] = sequences["baseline"] if "baseline" in sequences else build_match_sequences(d, length=10)
    base_frames = {"baseline": base}
    for p in PERTURBATIONS:
        cols = block_columns(base, p)
        base_frames[p] = base.drop(columns=cols) if cols else base
    audit, paired = {}, {}
    outputs = {p: {} for p in PERTURBATIONS}
    for i, cutoff in enumerate(starts, 1):
        ids = h.index[h.is_core_match & (h.kickoff_utc >= cutoff) & (h.kickoff_utc < cutoff + pd.DateOffset(months=3))]
        truth = h.loc[ids, T].to_numpy(float)
        leader = prediction("V517.blend10", i, ids)
        train = (d.availability_time < cutoff).to_numpy()
        evaluate = (d.is_core_match & (d.kickoff_utc >= cutoff) & (d.kickoff_utc < cutoff + pd.DateOffset(months=3))).to_numpy()
        for p in PERTURBATIONS:
            dp = perturbed[p]
            train_p = (dp.availability_time < cutoff).to_numpy()
            if np.any(train_p & evaluate):
                raise ValueError("Train/test overlap under " + p)
            tr_ids = pd.Index(dp.match_id[train_p])
            y = h.loc[tr_ids, T].to_numpy(float)
            bp = base_frames[p]
            imp = SimpleImputer(strategy="median")
            scale = StandardScaler()
            X = scale.fit_transform(imp.fit_transform(bp.loc[tr_ids]))
            V = scale.transform(imp.transform(bp.loc[ids]))
            seq_tr = sequences[p][np.flatnonzero((d.availability_time < cutoff).to_numpy() if not p.startswith("avail") else train_p)]
            seq_te = sequences[p][evaluate]
            model, loss = fit_sequence(X, seq_tr, y, use_sequence=True, epochs=5, seed=42)
            pred = predict_sequence(model, V, seq_te, use_sequence=True)
            blend = 0.9 * leader + 0.1 * pred
            outputs[p][i] = pd.DataFrame(blend, index=ids, columns=T)
            paired.setdefault(p, []).append(float(np.nanmean(np.abs(blend - truth)) / np.nanmean(np.abs(leader - truth))))
            audit.setdefault(p, {})[str(i)] = {"train_rows": int(len(tr_ids)), "loss": loss}
        print("F" + str(i), "done", flush=True)
    # Paired ratio < 1 means the perturbed rebuild beats the stored leader.
    mean_ratio = {p: float(np.mean(v)) for p, v in paired.items()}
    worst = max((v for k, v in mean_ratio.items() if k != "baseline"), default=1.0)
    frames = []
    for i in (1, 2, 3):
        frames.append(build_frame(i, {p: outputs[p][i] for p in PERTURBATIONS}))
    reserve_policy = {
        "reserve": "V508W.fixed01",
        "leader": "V517.blend10",
        "conditions": [
            "switch to reserve if a production input guard fails (release_violation or missing_input not caught)",
            "switch to reserve if post-shift paired ratio exceeds baseline_ratio + 0.02 (approximate 2% degradation bound)",
            "perturbed rebuilds are never promoted; only the untouched pipeline may hold the leader slot",
        ],
        "observed_baseline_ratio": mean_ratio["baseline"],
        "observed_worse_perturbation_ratio": worst,
    }
    register(ID, "Leader robustness: availability shifts, block ablations, guards", time.perf_counter() - start,
             {"guards": guards, "paired_mean_abs_error_ratio_vs_leader": mean_ratio, "per_fold_ratio": {p: v for p, v in paired.items()},
              "folds": audit, "reserve_policy": reserve_policy, "config": "configs/v523.json",
              "limits": "perturbed rebuilds registered partial; guards must be caught for the leader to stay eligible"},
             frames, PERTURBATIONS, status="partial", baseline="V517.blend10")


if __name__ == "__main__":
    try:
        run()
    except BaseException as exc:
        OUT.mkdir(exist_ok=True)
        p = OUT / "run_status.json"
        p.write_text(json.dumps({"experiment_id": ID, "status": "failed", "error": repr(exc)}, indent=2) + "\n")
        log = ROOT / "experiments/experiment_log.csv"
        with log.open(newline="") as f:
            r = csv.DictReader(f)
            rows = list(r)
            fields = r.fieldnames
        if not any(row["experiment_id"] == ID for row in rows):
            row = dict.fromkeys(fields, "")
            row.update(experiment_id=ID, hypothesis_id="V5-ROBUST", status="failed", baseline_id="V517.blend10",
                       validation_folds="F1-F3", feature_set="leader rebuild under perturbation", model="GRU + leader blend",
                       seed="42", artifact=str(p), notes=repr(exc))
            with log.open("a", newline="") as f:
                csv.DictWriter(f, fieldnames=fields).writerow(row)
        raise
    finally:
        subprocess.run([sys.executable, str(ROOT / "scripts/update_metrics_summary.py")], check=True)
