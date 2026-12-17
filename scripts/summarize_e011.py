"""Summarize saved E011 OOF predictions and paired uncertainty without refitting."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from src.count_metrics import TARGETS, count_metrics
from src.research_diagnostics import calibration, paired_block_bootstrap

OUT = ROOT / "experiments/results/E011"
frames = [pd.read_parquet(OUT / f"F{i}.parquet") for i in (1, 2, 3)]
all_rows = pd.concat(frames)
assert all_rows.index.is_unique
names = ["E001", "E002", "E003", "E004", "E005", "E006", "E007", "E008_frozen", "E009"]
summary = {"policy": "Pooled OOF diagnostics; weekly paired bootstrap, 1000 draws, seed 42. Selection data reused.",
           "fold_rows": [len(f) for f in frames], "models": {}, "comparisons": {}, "segments": {}}

def predictions(frame, name):
    return frame[[f"{name}__{t}" for t in TARGETS]].rename(columns={f"{name}__{t}": t for t in TARGETS})

for name in names:
    fold_metrics = [count_metrics(f.loc[:, list(TARGETS)], predictions(f, name)) for f in frames]
    summary["models"][name] = {
        "macro_metrics": {m: float(np.mean([f[m]["value"] for f in fold_metrics])) for m in fold_metrics[0]},
        "pooled_calibration": {t: calibration(all_rows[t], predictions(all_rows, name)[t]) for t in TARGETS}}
for base, candidate in [("E005", "E006"), ("E005", "E009"), ("E006", "E009"),
                         ("E005", "E007"), ("E005", "E008_frozen")]:
    results = {}
    b, c = predictions(all_rows, base), predictions(all_rows, candidate)
    for t in TARGETS:
        results[t] = {loss: paired_block_bootstrap(all_rows[t], b[t], c[t], all_rows.kickoff_utc, loss=loss)
                      for loss in ("mae", "deviance")}
    for label, (h, a) in {"total_goals": TARGETS[:2], "total_corners": TARGETS[2:]}.items():
        results[label] = {"mae": paired_block_bootstrap(all_rows[h] + all_rows[a], b[h] + b[a], c[h] + c[a],
                                                        all_rows.kickoff_utc)}
    summary["comparisons"][f"{candidate}_minus_{base}"] = results
for segment in ("league_id", "season_id", "month", "history_bucket", "feed1_history"):
    rows = []
    for value, group in all_rows.groupby(segment, dropna=False, observed=True):
        base, cand = predictions(group, "E005"), predictions(group, "E009")
        for t in TARGETS:
            ok = group[t].notna()
            if not ok.any():
                continue
            y = group.loc[ok, t]
            rows.append({"segment": str(value), "target": t, "n": int(ok.sum()),
                         "base_mae": float((y - base.loc[ok, t]).abs().mean()),
                         "candidate_mae": float((y - cand.loc[ok, t]).abs().mean()),
                         "base_bias": float((base.loc[ok, t] - y).mean()),
                         "candidate_bias": float((cand.loc[ok, t] - y).mean())})
    summary["segments"][segment] = rows
for f in frames:
    w0 = predictions(f, "E009_w0")
    w1 = predictions(f, "E009_w1")
    assert np.array_equal(w0.to_numpy(), predictions(f, "E005").to_numpy())
    assert np.array_equal(w1.to_numpy(), predictions(f, "E006").to_numpy())
(OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
print("E011 summary saved", summary["fold_rows"])
