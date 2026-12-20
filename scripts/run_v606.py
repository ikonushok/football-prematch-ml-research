"""V606: unused statistic channel groups under the admitted availability contract.

Repeat of V504 (five channel groups alone, union, leave-one-out) after the
owner availability decision of 2026-12-20 (docs/availability_ledger.md).
Reuses V504 cached channel features and fold component predictions, which are
leader-independent; restacks against the current leader and registers with
status completed.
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

from run_v404_v407 import frame
from run_v408_v414 import STARTS, ids_for
from v3_oof import T, h, results, stack_arrays
from v3_registry import control, register

ID = "V606"
OUT = results / ID
SRC = results / "V504"

GROUPS = {
    "pressure": ["sbox", "tbox"],
    "blocks": ["sblk"],
    "defense": ["clr", "intc", "tack"],
    "chances": ["sxgot", "snpxg", "nsh", "nxg"],
    "territory": ["poss", "pas"],
}


def run():
    tick = time.perf_counter()
    if OUT.exists() and (OUT / "run_status.json").exists():
        raise FileExistsError(ID)
    if control() != "V605.fixed_blend":
        raise ValueError("Frozen control changed: " + str(control()))
    features = pd.read_parquet(SRC / "channel_features.parquet")
    names = list(GROUPS) + ["union"] + ["minus_" + g for g in GROUPS]
    stored = {}
    for name in names:
        parts = []
        for position in range(len(STARTS)):
            saved = pd.read_parquet(SRC / "components" / name / f"F{position}.parquet")
            parts.append({n: saved[[f"{n}__{t}" for t in T]].set_axis(T, axis=1)
                          for n in ("hist", "poisson_glm", "median")})
        stored[name] = parts

    frames = []
    selection = {}
    candidate_names = []
    for fold in (1, 2, 3):
        ids = ids_for(STARTS[fold])
        predictions = {}
        selection[str(fold)] = {}
        for name in names:
            previous, current = stored[name][fold - 1], stored[name][fold]
            inner_ids = previous["hist"].index[
                (h.loc[previous["hist"].index, "availability_time"] < STARTS[fold])]
            y = h.loc[inner_ids, T].to_numpy(float)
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
        "Unused stat channel groups alone, union, and leave-one-out under admitted availability",
        time.perf_counter() - tick,
        {"selection": selection, "groups": GROUPS,
         "config": "configs/v606.json",
         "availability": "owner decision 2026-12-20 (docs/availability_ledger.md); "
                         "semantics unverified: neutral names; "
                         "component caches reused from V504 (leader-independent); "
                         "no independent holdout"},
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
            row.update(experiment_id=ID, hypothesis_id="V6-CHANNELS", status="failed",
                       baseline_id=control(), validation_folds="F1-F3",
                       feature_set="unused stat channel groups", model="v3 stack", seed="42",
                       artifact=str(p), notes=repr(exc))
            with log.open("a", newline="") as f:
                csv.DictWriter(f, fieldnames=fields).writerow(row)
        raise
    finally:
        import subprocess
        subprocess.run([sys.executable, str(ROOT / "scripts/update_metrics_summary.py")], check=True)
