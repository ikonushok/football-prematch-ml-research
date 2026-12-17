"""Compute fold-stratified block bootstrap scores from E011 OOF artifacts."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd
from src.research_diagnostics import paired_macro_bootstrap

out = ROOT / "experiments/results/E011"
folds = [pd.read_parquet(out / f"F{i}.parquet") for i in (1, 2, 3)]
results = {}
for base, candidate in (("E005", "E006"), ("E005", "E009"), ("E006", "E009"), ("E005", "E007"), ("E005", "E008_frozen")):
    results[f"{candidate}_vs_{base}"] = [
        paired_macro_bootstrap(folds, base=base, candidate=candidate, block_days=days)
        for days in (7, 14, 28)]
(out / "paired_macro.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
print("E011 paired macro bootstrap saved")
