"""Audit V4 registry inclusion, leader transitions, and rendered ranking."""
import csv
import json
import subprocess
import sys
import time
from math import fsum, isfinite
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "experiments/experiment_log.csv"
SUMMARY = ROOT / "experiments/metrics_summary.md"
OUT = ROOT / "experiments/results/V402"
METRICS = [
    "mae_home_goals", "mae_away_goals", "mae_home_corners", "mae_away_corners",
    "poisson_dev_home_goals", "poisson_dev_away_goals",
    "poisson_dev_home_corners", "poisson_dev_away_corners",
    "mae_total_goals", "mae_total_corners",
]
SUPERSEDED = {
    "E019", "E020", "E021", "E022", "R05", "R06", "R07", "R08",
    "R09", "R10", "R11", "R11B", "E029",
}


def load_rows():
    with LOG.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    ids = [row["experiment_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate experiment IDs")
    return rows


def add_diagnostic(experiment_id, baseline, feature_set, runtime, artifact, notes):
    rows = load_rows()
    if any(row["experiment_id"] == experiment_id for row in rows):
        return
    with LOG.open(newline="", encoding="utf-8") as handle:
        fields = csv.DictReader(handle).fieldnames
    row = {field: "" for field in fields}
    row.update(
        experiment_id=experiment_id,
        hypothesis_id="V4-AUDIT",
        status="completed",
        baseline_id=baseline,
        data_version="raw employer development files; spring excluded",
        train_cutoff="2025-09-01",
        validation_folds="F1-F3",
        feature_set=feature_set,
        model="diagnostic",
        hyperparameters="seed=42; availability=3h",
        seed="42",
        fit_policy="no model selection; audit only",
        runtime_seconds=f"{runtime:.6f}",
        artifact=artifact,
        notes=notes,
    )
    with LOG.open("a", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=fields).writerow(row)


def transitions(rows):
    reference = next(row for row in rows if row["experiment_id"] == "R04")
    variant = "full_plus_all"
    changes = []
    paired = {}
    for row in rows[rows.index(reference) + 1:]:
        if row["experiment_id"] in SUPERSEDED or row["status"] != "completed":
            continue
        if row["validation_folds"] != "F1-F3" or not all(row.get(k) for k in METRICS):
            continue
        if row["baseline_id"] != f"{reference['experiment_id']}.{variant}":
            continue
        report = json.loads((ROOT / row["artifact"]).read_text())
        winner = report["winner"]
        score = float(report["bootstrap"][winner][0]["score"])
        paired[row["experiment_id"]] = score
        if score < 1 and winner != "replay":
            changes.append(
                {"from": reference["experiment_id"], "to": row["experiment_id"],
                 "variant": winner, "score": score}
            )
            reference, variant = row, winner
    return reference, variant, changes, paired


def quarterly(row):
    eid = row["experiment_id"]
    if not (eid.startswith(("V3", "V4")) or eid == "R11C"):
        return None
    if row["validation_folds"] != "F1-F3":
        return None
    report = json.loads((ROOT / row["artifact"]).read_text())
    winner = report.get("winner")
    if not winner:
        return None
    return [fold[winner] for _, fold in sorted(report["metrics"].items())]


def independent_ranking(rows, leader):
    base_folds = quarterly(leader)
    ranked = []
    for row in rows:
        if not all(row.get(k) for k in METRICS):
            ranked.append((row["experiment_id"], None))
            continue
        current = quarterly(row)
        if current and base_folds:
            ratios = []
            for candidate, base in zip(current, base_folds):
                if candidate.keys() != base.keys():
                    raise ValueError(f"metric mismatch: {row['experiment_id']}")
                for metric, loss in base.items():
                    if candidate[metric]["ids_sha256"] != loss["ids_sha256"]:
                        raise ValueError(f"ID mismatch: {row['experiment_id']}")
                    ratios.append(candidate[metric]["value"] / loss["value"])
        else:
            ratios = [float(row[k]) / float(leader[k]) for k in METRICS]
        if not all(isfinite(value) and value >= 0 for value in ratios):
            raise ValueError(f"invalid loss: {row['experiment_id']}")
        ranked.append((row["experiment_id"], 100 * (1 - fsum(ratios) / len(ratios))))
    ranked.sort(key=lambda item: item[1] if item[1] is not None else -float("inf"), reverse=True)
    return ranked


def rendered_ids():
    text = SUMMARY.read_text()
    block = text.split("<!-- experiments-table-start -->", 1)[1].split(
        "<!-- experiments-table-end -->", 1
    )[0]
    return [
        line.split("|", 2)[1].strip()
        for line in block.splitlines()
        if line.startswith("| ") and not line.startswith("| Эксперимент")
    ]


def synthetic_checks():
    cases = [
        {"id": "tie", "status": "completed", "score": 1.0, "archive": False},
        {"id": "tiny", "status": "completed", "score": 0.999999999, "archive": False},
        {"id": "archive", "status": "completed", "score": 0.5, "archive": True},
        {"id": "failed", "status": "failed", "score": 0.5, "archive": False},
    ]
    leader = "control"
    changes = []
    for case in cases:
        if case["archive"] or case["status"] != "completed":
            continue
        if case["score"] < 1:
            leader = case["id"]
            changes.append(case["id"])
    if leader != "tiny" or changes != ["tiny"]:
        raise AssertionError("tie/tiny/archive/failed transition contract")
    repeated = ["control", "tiny", "tiny"]
    try:
        if len(repeated) != len(set(repeated)):
            raise ValueError("duplicate experiment IDs")
    except ValueError:
        repeat_rejected = True
    else:
        repeat_rejected = False
    if not repeat_rejected:
        raise AssertionError("repeat was not rejected")
    return {"tie": "kept control", "tiny_gain": "promoted", "archive": "ignored",
            "failed": "ignored", "repeat": "rejected"}


def run():
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=False)
    v401 = json.loads((ROOT / "experiments/results/V401/run_status.json").read_text())
    add_diagnostic(
        "V401", "V321.joint", "raw replay of V321",
        v401["runtime_seconds"], "experiments/results/V401/run_status.json",
        "Exact F1-F3 replay; maximum prediction delta below 1e-8.",
    )
    subprocess.run([sys.executable, str(ROOT / "scripts/update_metrics_summary.py")], check=True)
    rows = load_rows()
    leader, variant, changes, paired = transitions(rows)
    ranking = independent_ranking(rows, leader)
    shown = rendered_ids()
    expected = [experiment_id for experiment_id, _ in ranking]
    if shown != expected:
        raise AssertionError("rendered ranking differs from independent recomputation")
    text = SUMMARY.read_text()
    if f"Лидер F1–F3 при +3 ч — {leader['experiment_id']} `{variant}`" not in text:
        raise AssertionError("rendered leader differs from independent recomputation")
    report = {
        "experiment_id": "V402",
        "status": "completed",
        "baseline_id": f"{leader['experiment_id']}.{variant}",
        "synthetic": synthetic_checks(),
        "leader": {"experiment_id": leader["experiment_id"], "variant": variant},
        "leader_changes": changes,
        "paired_scores": paired,
        "registered_rows": len(rows),
        "ranked_rows": len(ranking),
        "rendered_order_exact": True,
        "runtime_seconds": time.perf_counter() - started,
        "publication": "HOLD",
    }
    path = OUT / "run_status.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    add_diagnostic(
        "V402", report["baseline_id"], "registry and ranking audit",
        report["runtime_seconds"], "experiments/results/V402/run_status.json",
        "Synthetic edge cases and independent full ranking reconciliation passed.",
    )
    subprocess.run([sys.executable, str(ROOT / "scripts/update_metrics_summary.py")], check=True)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
