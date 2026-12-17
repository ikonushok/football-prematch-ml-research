"""Measure development training coverage without interpreting provider codes."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow as pa
import pyarrow.parquet as pq

OUT = ROOT / "experiments/results/E011/coverage.json"
CUTOFFS = {"F1": "2025-03-01", "F2": "2025-06-01", "F3": "2025-09-01"}
if OUT.exists():
    raise FileExistsError(OUT)
opened = pd.read_parquet(ROOT / "data/open_matches.parquet",
                         filters=[("kickoff_utc", "<", pd.Timestamp("2025-09-01"))])
core_ids = pd.read_parquet(ROOT / "data/core_matches.parquet", columns=["match_id"],
                           filters=[("kickoff_utc", "<", pd.Timestamp("2025-09-01"))]).match_id
opened["available"] = opened.kickoff_utc + pd.Timedelta(hours=3)
masks = {k: (opened.kickoff_utc < pd.Timestamp(v)) & (opened.available < pd.Timestamp(v))
         for k,v in CUTOFFS.items()}
extended = [c for c in opened if c.endswith(("_h", "_a"))]
coverage = {"policy": "train only, synthetic +3h availability; presence does not establish publication time",
            "extended_fields": {}, "feeds": {}}
for fold, mask in masks.items():
    part = opened.loc[mask]
    coverage["extended_fields"][fold] = {
        "n": len(part), "core_n": int(part.match_id.isin(core_ids).sum()),
        "nonnull": {c: int(part[c].notna().sum()) for c in extended},
        "core_nonnull": {c: int(part.loc[part.match_id.isin(core_ids), c].notna().sum()) for c in extended}}
allowed = opened.set_index("match_id")["available"]
ids = pa.array(allowed.index.to_numpy())
for feed in (1, 2, 3):
    print(f"E011 coverage: feed {feed}", flush=True)
    file = pq.ParquetFile(ROOT / f"data/feed{feed}_events.parquet")
    seen = set()
    for batch in file.iter_batches(batch_size=1_000_000, columns=["match_id", "event_time"]):
        batch = batch.filter(pc.is_in(batch.column("match_id"), value_set=ids))
        if not batch.num_rows:
            continue
        chunk = batch.to_pandas()
        gate = chunk.match_id.map(allowed)
        valid = pd.to_datetime(chunk.event_time, utc=True) < pd.to_datetime(gate, utc=True)
        seen.update(chunk.loc[valid, "match_id"].unique())
    coverage["feeds"][str(feed)] = {}
    for fold, mask in masks.items():
        part = opened.loc[mask]
        present = part.match_id.isin(seen)
        coverage["feeds"][str(feed)][fold] = {"n": len(part), "with_events": int(present.sum()),
            "core_n": int(part.match_id.isin(core_ids).sum()),
            "core_with_events": int((present & part.match_id.isin(core_ids)).sum())}
OUT.write_text(json.dumps(coverage, ensure_ascii=False, indent=2) + "\n")
