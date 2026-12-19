"""Verify corrected selection masks against the original development replays."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from src.availability import released_labels
from src.count_metrics import TARGETS, count_metrics

results = ROOT / "experiments/results"
registry = ROOT / "experiments/experiment_log.csv"
folds = json.loads((ROOT / "configs/e005.json").read_text())["folds"]


def read(path):
    return json.loads(path.read_text())


def audit(eid):
    old = eid.removesuffix("R01")
    out = results / eid
    status = read(out / "run_status.json")
    delay = status.get("delay_hours", 3)
    records, scores = {}, []
    for fold in folds:
        fid = fold["id"]
        start = pd.Timestamp(fold["start"])
        last = pd.read_parquet(results / "E028" / f"{fid}_inner2.parquet")
        last["availability_time"] = last.kickoff_utc + pd.Timedelta(hours=delay)
        valid = released_labels(last, last, start)
        assert (valid.availability_time < start).all()
        ids = sorted(map(int, last.index.difference(valid.index)))
        assert len(ids) == {3:[4,12,15],24:[101,129,269]}[delay][int(fid[-1])-1]
        mask = count_metrics(valid, pd.DataFrame(1., index=valid.index, columns=TARGETS))
        if old.startswith("E012"):
            trials = read(out / f"{fid}_inner_1.json").values()
            label, previous = "E012R01", "E012"
        elif old == "E027":
            trials = [r["metrics"] for r in map(json.loads,(out / f"{fid}_trials.jsonl").read_text().splitlines())
                      if r["key"].startswith(("inner2_", "seed_", "curve_"))]
            label = previous = "selected"
        else:
            from src.residual_ensemble import ensemble_predictions
            train = pd.concat(pd.read_parquet(out / f"{fid}_inner{i}.parquet") for i in range(3))
            train["availability_time"] = train.kickoff_utc + pd.Timedelta(hours=delay)
            train = released_labels(train, train, start)
            assert train.availability_time.max() < start and train.index.is_unique
            names = read(ROOT / "configs/e028.json")["components"]
            parts = {n:train[[n+"__"+t for t in TARGETS]].set_axis(TARGETS,axis=1) for n in names}
            _, weights = ensemble_predictions(train[list(TARGETS)], parts, parts, names)
            for t in TARGETS:
                np.testing.assert_allclose(list(weights[t]["weighted"].values()),
                                           list(status["weights"][fid][t]["weighted"].values()),atol=1e-7)
            trials = []
            label = previous = "weighted"
        if old != "E028":
            assert len(trials) >= 4
        for trial in trials:
            assert all(trial[k]["ids_sha256"] == mask[k]["ids_sha256"] for k in mask)
        a = pd.read_parquet(results / old / f"{fid}.parquet")
        b = pd.read_parquet(out / f"{fid}.parquet")
        assert a.index.is_unique and b.index.is_unique and set(a.index)==set(b.index)
        pd.testing.assert_frame_equal(a[list(TARGETS)], b.loc[a.index,list(TARGETS)])
        def metrics(frame, name):
            return count_metrics(frame,frame[[name+"__"+t for t in TARGETS]].set_axis(TARGETS,axis=1))
        m, orig = metrics(b,label), metrics(a,previous)
        assert all(m[k]["ids_sha256"] == orig[k]["ids_sha256"] for k in m)
        scores.append(m)
        records[fid] = dict(excluded_ids=ids, latest=str(valid.availability_time.max()),
                            outer_n=len(a), delta={k:m[k]["value"]-orig[k]["value"] for k in m})
    (out/"audit.json").write_text(json.dumps(records,indent=2)+"\n")
    with registry.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    if old.startswith("E012") and not any(r["experiment_id"]==eid for r in rows):
        row = next(r.copy() for r in rows if r["experiment_id"]==old)
        row.update(experiment_id=eid,artifact=f"experiments/results/{eid}/run_status.json",
                   runtime_seconds=status["runtime_seconds"],notes="R01 strict inner label availability",
                   hyperparameters=f"delay={delay}h; EWMA={list(status['selected'].values())}; seed=42",
                   status="completed" if status["confirmation_gate"] else "rejected")
        for col in fields[12:22]:
            key = col.replace("mae_", "MAE_").replace("poisson_dev_", "deviance_")
            if "total" not in key:
                key += "_90"
            row[col] = np.mean([m[key]["value"] for m in scores])
        with registry.open("a",newline="") as stream:
            csv.DictWriter(stream,fieldnames=fields).writerow(row)
        subprocess.run([sys.executable, "scripts/update_metrics_summary.py"],cwd=ROOT,check=True)
    print(eid, status.get("selected"),status.get("score"),[max(map(abs,r["delta"].values())) for r in records.values()])


if __name__ == "__main__":
    for eid in sys.argv[1:]:
        audit(eid)
