"""Verify input identities and demonstrate histogram binning seed sensitivity."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from sklearn.ensemble._hist_gradient_boosting.binning import _BinMapper

out = ROOT / "experiments/results/E011"
expected = json.loads((ROOT / "docs/eda_evidence.json").read_text())["files"]
files = ["README_RU.md", "notebooks/take_home.ipynb", "data/core_matches.parquet",
         "data/open_matches.parquet", *[f"data/feed{i}_events.parquet" for i in (1, 2, 3)]]
hashes = {}
for name in files:
    digest = hashlib.sha256()
    with (ROOT / name).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    hashes[name] = {"sha256": digest.hexdigest(), "matches_eda": digest.hexdigest() == expected[name]["sha256"]}
assert all(v["matches_eda"] for v in hashes.values())
x = np.random.default_rng(42).normal(size=(210001, 2))
def bins(seed):
    mapper = _BinMapper(n_bins=32, random_state=seed).fit(x)
    return np.concatenate(mapper.bin_thresholds_)
a, b, repeated = bins(1), bins(2), bins(1)
assert np.array_equal(a, repeated)
assert not np.array_equal(a, b)
result = {"inputs": hashes, "binning_fixture": {"rows": len(x), "subsample": 200000,
          "same_seed_equal": bool(np.array_equal(a, repeated)), "different_seed_equal": bool(np.array_equal(a, b)),
          "max_threshold_difference": float(np.max(np.abs(a-b)))},
          "interpretation": "Demonstrates seed sensitivity above the binning subsample threshold; historical RNG state was not saved."}
(out / "contracts.json").write_text(json.dumps(result, indent=2) + "\n")
print("E011 input hashes and binning fixture verified")
