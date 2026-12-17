"""Summarize E012 saved outer predictions and compare fixed masks."""
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from src.count_metrics import TARGETS
from src.research_diagnostics import calibration, paired_block_bootstrap

out = ROOT / "experiments/results/E012"
frames = [pd.read_parquet(out / f"F{i}.parquet") for i in (1, 2, 3)]
all_rows = pd.concat(frames)
assert all_rows.index.is_unique
metrics = [json.loads((out / f"F{i}_metrics.json").read_text()) for i in (1, 2, 3)]
result = {"folds": {}, "pooled": {}, "family_scores": {}}
for i, m in enumerate(metrics, 1):
    ratios = {k: m["metrics"][m["selected"]][k]["value"] / v["value"]
              for k,v in m["metrics"]["control"].items()}
    result["folds"][f"F{i}"] = {"selected": m["selected"], "ratios": ratios}
for family, tokens in (("goals", ["goals"]), ("corners", ["corners"])):
    result["family_scores"][family] = float(np.mean([
        np.mean([v for k,v in f["ratios"].items() if any(t in k for t in tokens)])
        for f in result["folds"].values()]))
for target in TARGETS:
    y = all_rows[target]
    base, pred = (all_rows[f"{n}__{target}"] for n in ("control", "E012"))
    result["pooled"][target] = {"control": calibration(y, base), "candidate": calibration(y, pred),
       "paired": {loss: paired_block_bootstrap(y, base, pred, all_rows.kickoff_utc, loss=loss)
                  for loss in ("mae", "deviance")}}
(out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
print("E012 summary saved", result["family_scores"])
