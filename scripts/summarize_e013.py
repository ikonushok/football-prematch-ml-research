"""Compare saved E013 variants, including the incremental value of both ratings."""
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd
from src.research_diagnostics import paired_macro_bootstrap

out = ROOT / "experiments/results/E013"
frames = [pd.read_parquet(out / f"F{i}.parquet") for i in (1, 2, 3)]
assert pd.concat(frames).index.is_unique
metrics = [json.loads((out / f"F{i}_metrics.json").read_text()) for i in (1, 2, 3)]
result = {"both_vs_margin": [paired_macro_bootstrap(frames, base="elo_margin", candidate="both", block_days=d)
                              for d in (7, 14, 28)], "macro_metrics": {}}
for name in ("control", "elo_result", "elo_margin", "both"):
    result["macro_metrics"][name] = {
        k: sum(m[name][k]["value"] for m in metrics)/len(metrics) for k in metrics[0][name]}
for m in metrics:
    for name in ("elo_result", "elo_margin", "both"):
        assert all(m[name][k]["ids_sha256"] == v["ids_sha256"] for k,v in m["control"].items())
(out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
print("E013 summary saved")
