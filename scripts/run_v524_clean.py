"""Clean autonomous rebuild of the V517.blend10 leader pipeline (single run).

Writes per-fold predictions, model state dicts and run metrics to the output
directory given as argv[1]. No registration, no leaderboard side effects.
Used by run_v524.py for the two clean autonomous runs.
"""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "4"
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from src.final_history import build_base
from src.match_sequences import build_match_sequences
from src.sequence_count import fit_sequence, predict_sequence
from run_v404_v407 import prediction
from v3_oof import T, results


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    d = pd.read_parquet(results / "V302/matches.parquet")
    if not d.match_id.is_unique or not (d.kickoff_utc < pd.Timestamp("2025-12-01")).all():
        raise ValueError("Invalid data membership")
    h = d.set_index("match_id")
    base = build_base(d)
    sequences = build_match_sequences(d, length=10)
    starts = pd.date_range("2025-03-01", periods=3, freq="3MS")
    report = {"folds": {}, "input_sha256": hashlib.sha256(open(results / "V302/matches.parquet", "rb").read()).hexdigest()}
    for i, cutoff in enumerate(starts, 1):
        train = (d.availability_time < cutoff).to_numpy()
        evaluate = (d.is_core_match & (d.kickoff_utc >= cutoff) & (d.kickoff_utc < cutoff + pd.DateOffset(months=3))).to_numpy()
        if np.any(train & evaluate):
            raise ValueError("Train/test overlap")
        train_ids = pd.Index(d.match_id[train])
        ids = pd.Index(d.match_id[evaluate])
        leader = prediction("V517.blend10", i, ids)
        imp = SimpleImputer(strategy="median")
        scale = StandardScaler()
        X = scale.fit_transform(imp.fit_transform(base.loc[train_ids]))
        V = scale.transform(imp.transform(base.loc[ids]))
        y = h.loc[train_ids, T].to_numpy(float)
        model, loss = fit_sequence(X, sequences[train], y, use_sequence=True, epochs=5, seed=42)
        pred = predict_sequence(model, V, sequences[evaluate], use_sequence=True)
        blend = pd.DataFrame(0.9 * leader + 0.1 * pred, index=ids, columns=T)
        blend.to_parquet(out / f"F{i}.parquet")
        torch.save(model.state_dict(), out / f"model_F{i}.pt")
        report["folds"][str(i)] = {"train_rows": int(len(train_ids)), "test_rows": int(len(ids)), "loss": loss}
        print("F" + str(i), "done", flush=True)
    report["wall_seconds"] = time.perf_counter() - start
    report["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    report["torch_version"] = torch.__version__
    report["python"] = sys.version
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
