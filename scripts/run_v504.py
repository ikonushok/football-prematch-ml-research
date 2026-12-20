"""V504: five unverified-statistic channel groups, alone, union, and leave-one-out.

Channels are raw employer match statistics whose exact semantics and publication
times are NOT confirmed (docs/data_dictionary.md). Features are availability-
gated team histories from src/stat_channel_history. Predictive results are
retained as research evidence; per the V520 precedent the experiment is
registered blocked_source and cannot change the admissible leader.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import os
os.chdir(ROOT)

from run_r11c import read_config, root
from run_v404_v407 import frame
from run_v408_v414 import COMMON_BASE, QUALITY, ADJUSTED, H, STARTS, ids_for, event_features
from src.stat_channel_history import build_channel_history, opponent_relative
from v3_oof import T, results, stack_arrays
from v3_registry import control, register

ID = "V504"
OUT = results / ID

GROUPS = {
    "pressure": ["sbox", "tbox"],
    "blocks": ["sblk"],
    "defense": ["clr", "intc", "tack"],
    "chances": ["sxgot", "snpxg", "nsh", "nxg"],
    "territory": ["poss", "pas"],
}
ALL_CHANNELS = [c for g in GROUPS.values() for c in g]


def channel_frame():
    cache = results / ID / "channel_features.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    d = H.reset_index()
    f = build_channel_history(d, ALL_CHANNELS)
    out = f.join(opponent_relative(f, ALL_CHANNELS))
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cache)
    return out


def group_block(features, channels):
    cols = []
    for ch in channels:
        cols += [f"home_ch_{ch}_n", f"home_ch_{ch}_mean", f"home_ch_{ch}_venue_mean",
                 f"home_ch_{ch}_ewma", f"away_ch_{ch}_n", f"away_ch_{ch}_mean",
                 f"away_ch_{ch}_venue_mean", f"away_ch_{ch}_ewma", f"rel_ch_{ch}_mean"]
    missing = [c for c in cols if c not in features]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")
    return features[cols]


def variants(features):
    blocks = {g: group_block(features, chs) for g, chs in GROUPS.items()}
    union = pd.concat(blocks.values(), axis=1)
    out = dict(blocks)
    out["union"] = union
    for g in GROUPS:
        out["minus_" + g] = union.drop(columns=blocks[g].columns)
    return out


def run():
    tick = time.perf_counter()
    if OUT.exists() and (OUT / "run_status.json").exists():
        raise FileExistsError(ID)
    if control() != "V517.blend10":
        raise ValueError("Frozen control changed: " + str(control()))
    features = channel_frame()
    blocks = variants(features)
    audit = {"feature_columns": {k: int(v.shape[1]) for k, v in blocks.items()},
             "channel_coverage": features.notna().mean().round(4).to_dict(),
             "semantics": "unverified; publication times unknown; research only"}
    cfg = read_config(root, "final")
    for target_weights in cfg["weights"].values():
        target_weights.clear()
        target_weights.update({"hist": 1 / 3, "poisson_glm": 1 / 3, "median": 1 / 3})

    stored = {name: [] for name in blocks}
    for name, extra in blocks.items():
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
            from run_r11c import predict
            fitted = predict(root, H, start, ids, common, goals, cfg, components=True)
            joined = pd.concat([fitted[n].add_prefix(n + "__") for n in fitted], axis=1)
            cache.parent.mkdir(parents=True, exist_ok=True)
            joined.to_parquet(cache)
            stored[name].append(fitted)
            print(ID, name, "fold", position, flush=True)

    frames = []
    selection = {}
    candidate_names = []
    for fold in (1, 2, 3):
        ids = ids_for(STARTS[fold])
        predictions = {}
        selection[str(fold)] = {}
        for name in blocks:
            previous, current = stored[name][fold - 1], stored[name][fold]
            inner_ids = previous["hist"].index[H.loc[previous["hist"].index, "availability_time"] < STARTS[fold]]
            y = H.loc[inner_ids, T].to_numpy(float)
            train = np.stack([previous[f].loc[inner_ids, T] for f in ("hist", "poisson_glm", "median")], axis=2)
            outer = np.stack([current[f].loc[ids, T] for f in ("hist", "poisson_glm", "median")], axis=2)
            predictions[name] = stack_arrays(train, outer, y)
            selection[str(fold)][name] = {"inner_rows": len(inner_ids)}
        if not candidate_names:
            candidate_names = list(predictions)
        frames.append(frame(fold, {n: pd.DataFrame(v, index=ids, columns=T) for n, v in predictions.items()}))

    for f in frames:
        for name in candidate_names:
            if np.array_equal(f.filter(like=name + "__").values, f.filter(like="leader__").values):
                raise ValueError("Duplicate leader: " + name)

    register(
        ID,
        "Five unverified channel groups alone, union, and leave-one-out retraining",
        time.perf_counter() - tick,
        {"selection": selection, "groups": {k: v for k, v in GROUPS.items()},
         "config": "configs/v504.json",
         "limits": "Channel semantics and publication times unverified (blocked_source); "
                   "results are research evidence only and cannot enter admissible selection; "
                   "synthetic 3h availability; no independent holdout"},
        frames,
        candidate_names,
        status="blocked_source",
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
            row.update(experiment_id=ID, hypothesis_id="V5-CHANNELS", status="failed",
                       baseline_id=control(), validation_folds="F1-F3",
                       feature_set="five unverified channel groups", model="v3 stack", seed="42",
                       artifact=str(p), notes=repr(exc))
            with log.open("a", newline="") as f:
                csv.DictWriter(f, fieldnames=fields).writerow(row)
        raise
    finally:
        import subprocess
        subprocess.run([sys.executable, str(ROOT / "scripts/update_metrics_summary.py")], check=True)
