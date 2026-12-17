"""Summarize E019 train-only inventory and semantic uncertainty."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/results/E019"


def main():
    d = pd.read_parquet(ROOT / "data/open_matches.parquet", columns=["match_id", "kickoff_utc"],
                        filters=[("kickoff_utc", "<", pd.Timestamp("2025-12-01"))]).reset_index(drop=True)
    folds = json.loads((ROOT / "configs/e005.json").read_text())["folds"]
    result = {}
    for feed in (1,2,3):
        m = sparse.load_npz(OUT / f"cache/feed{feed}.npz")
        result[str(feed)] = {}
        for fold in folds:
            fid = fold["id"]
            rows = np.flatnonzero((d.kickoff_utc + pd.Timedelta(hours=3) < pd.Timestamp(fold["start"])).to_numpy())
            book = json.loads((OUT / f"feed{feed}_{fid}_codebook.json").read_text())
            sub = m[rows]
            covered = int((sub.getnnz(axis=1) > 0).sum())
            counts = book["match_support"]
            candidates = []
            if counts:
                early, late = book["early_associations"], book["late_associations"]
                for i, code in enumerate(book["codes"]):
                    if counts[i] < 500 or not early or not late:
                        continue
                    e = [early[k]["correlation"][i] for k in ("home_goals", "away_goals")]
                    l = [late[k]["correlation"][i] for k in ("home_goals", "away_goals")]
                    score = min(abs(x) for x in e+l)
                    if all(x > 0 for x in e+l) or all(x < 0 for x in e+l):
                        candidates.append({"code": code, "min_abs_goal_correlation": score,
                                           "early_home_away": e, "late_home_away": l})
            candidates.sort(key=lambda x: -x["min_abs_goal_correlation"])
            result[str(feed)][fid] = {"train_matches": len(rows), "covered": covered,
                "support_thresholds": {str(k): sum(x >= k for x in counts) for k in (100,500,1000)},
                "consistent_goal_association_candidates": candidates[:5],
                "semantics_confirmed": False}
        del m
    (OUT / "inventory_summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
