"""V506: joint corner and shot learning via shared corner states with shot credit w.

Weights w in {0, 0.05, 0.15, 0.30, 0.60} plus an inner-window-selected w and an
ordinary-shots feature control. Stack component weights (hist, poisson_glm,
median) are fitted on the preceding inner quarter and frozen on the outer
fold, following run_v408_v414. Fixed feature composition per variant: exactly
four state columns per weight, or four shot summary columns for the control.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from run_r11c import predict, read_config, root
from run_v404_v407 import frame
from run_v408_v414 import COMMON_BASE, QUALITY, ADJUSTED, H, STARTS, ids_for, event_features
from src.v506_states import states_weighted_loop
from v3_history import observations
from v3_oof import T, results, stack_arrays
from v3_registry import control, register

ID = "V506"
OUT = results / ID
WEIGHTS = [0, 0.05, 0.15, 0.30, 0.60]
SHOT_COLS = ["mean_h_shots", "mean_a_shots", "mean_h_sot", "mean_a_sot"]


def blocks():
    d = pd.read_parquet(results / "V302/matches.parquet")
    obs = observations(d)
    states = {}
    for w in WEIGHTS:
        cache = OUT / f"states_w{str(w).replace('.', '')}.parquet"
        if cache.exists():
            states[w] = pd.read_parquet(cache)
        else:
            states[w] = states_weighted_loop(d, obs, w)
            OUT.mkdir(parents=True, exist_ok=True)
            states[w].to_parquet(cache)
    summary = pd.read_parquet(results / "V311/history/summary.parquet")[SHOT_COLS]
    features = {f"w{str(w).replace('.', '')}": states[w] for w in WEIGHTS}
    features["shots_control"] = summary
    return features


def run():
    tick = time.perf_counter()
    if OUT.exists() and (OUT / "run_status.json").exists():
        raise FileExistsError(ID)
    if control() != "V517.blend10":
        raise ValueError("Frozen control changed: " + str(control()))
    features = blocks()
    for name, block in features.items():
        if block.shape[1] != 4:
            raise ValueError(f"{name} has {block.shape[1]} columns, expected 4")
    cfg = read_config(root, "final")
    for target_weights in cfg["weights"].values():
        target_weights.clear()
        target_weights.update({"hist": 1 / 3, "poisson_glm": 1 / 3, "median": 1 / 3})

    stored = {name: [] for name in features}
    for name, extra in features.items():
        for position, start in enumerate(STARTS):
            cache = OUT / "components" / name / f"F{position}.parquet"
            if cache.exists():
                saved = pd.read_parquet(cache)
                stored[name].append({n: saved[[f"{n}__{t}" for t in T]].set_axis(T, axis=1)
                                     for n in ("hist", "poisson_glm", "median")})
                continue
            ids = pd.Series(ids_for(start), name="match_id")
            events = event_features(start, "full")
            common = COMMON_BASE.join(events).join(extra)
            goals = common.join(QUALITY).join(ADJUSTED)
            fitted = predict(root, H, start, ids, common, goals, cfg, components=True)
            joined = pd.concat([fitted[n].add_prefix(n + "__") for n in fitted], axis=1)
            cache.parent.mkdir(parents=True, exist_ok=True)
            joined.to_parquet(cache)
            stored[name].append(fitted)
            print(ID, name, "position", position, flush=True)

    wnames = [f"w{str(w).replace('.', '')}" for w in WEIGHTS]
    frames = []
    selection = {}
    candidate_names = []
    for fold in (1, 2, 3):
        ids = ids_for(STARTS[fold])
        predictions = {}
        selection[str(fold)] = {}
        inner_losses = {}
        for name in features:
            inner_ids = stored[name][fold - 1]["hist"].index[
                H.loc[stored[name][fold - 1]["hist"].index, "availability_time"] < STARTS[fold]]
            y_inner = H.loc[inner_ids, T].to_numpy(float)
            prev = stored[name][fold - 1]
            train = np.stack([prev[f].loc[inner_ids, T] for f in ("hist", "poisson_glm", "median")], axis=2)
            outer = np.stack([prev[f].loc[inner_ids, T] for f in ("hist", "poisson_glm", "median")], axis=2)
            inner_pred = stack_arrays(train, outer, y_inner)
            inner_losses[name] = float(np.nanmean(np.abs(inner_pred - y_inner) / np.maximum(y_inner, 1.0)))

            prev = stored[name][fold - 1]
            train = np.stack([prev[f].loc[inner_ids, T] for f in ("hist", "poisson_glm", "median")], axis=2)
            cur = stored[name][fold]
            outer = np.stack([cur[f].loc[ids, T] for f in ("hist", "poisson_glm", "median")], axis=2)
            predictions[name] = stack_arrays(train, outer, y_inner)
        selected = min(wnames, key=lambda n: inner_losses[n])
        predictions["inner_selected"] = predictions[selected]
        selection[str(fold)] = {"inner_relative_mae_by_variant": inner_losses, "selected_weight_variant": selected}
        if not candidate_names:
            candidate_names = list(predictions)
        frames.append(frame(fold, {n: pd.DataFrame(v, index=ids, columns=T) for n, v in predictions.items()}))

    for f in frames:
        for name in candidate_names:
            if np.array_equal(f.filter(like=name + "__").values, f.filter(like="leader__").values):
                raise ValueError("Duplicate leader: " + name)

    register(
        ID,
        "Joint corner-shot learning via shot-credit weights in shared corner states",
        time.perf_counter() - tick,
        {"selection": selection, "weights": WEIGHTS, "config": "configs/v506.json",
         "limits": "fixed four-feature composition per variant; inner-quarter selection of w and component weights; "
                   "w selected on inner window not on F1-F3; synthetic 3h availability; no independent holdout"},
        frames,
        candidate_names,
        status="completed",
        baseline=control(),
    )


if __name__ == "__main__":
    try:
        run()
    except BaseException as exc:
        OUT.mkdir(parents=True, exist_ok=True)
        p = OUT / "run_status.json"
        p.write_text(json.dumps({"experiment_id": ID, "status": "failed", "error": repr(exc)}, indent=2) + "\n")
        import csv
        log = ROOT / "experiments/experiment_log.csv"
        with log.open(newline="") as f:
            r = csv.DictReader(f)
            rows = list(r)
            fields = r.fieldnames
        if not any(row["experiment_id"] == ID for row in rows):
            row = dict.fromkeys(fields, "")
            row.update(experiment_id=ID, hypothesis_id="V5-JOINT", status="failed",
                       baseline_id=control(), validation_folds="F1-F3",
                       feature_set="joint corner-shot states", model="v3 stack", seed="42",
                       artifact=str(p), notes=repr(exc))
            with log.open("a", newline="") as f:
                csv.DictWriter(f, fieldnames=fields).writerow(row)
        raise
    finally:
        import subprocess
        subprocess.run([sys.executable, str(ROOT / "scripts/update_metrics_summary.py")], check=True)
