"""V514: verify three event feeds with train-only vocabularies.

Per feed and fold: pre-kickoff coverage, out-of-vocabulary rate of evaluation
events (vocabulary built only from training releases), frequency stability of
top codes between train and evaluation, and bigram-transition divergence
between train and evaluation over the train vocabulary. Provider semantics are
not shared: vocabularies and transitions are computed per feed separately.
Diagnostic only, no model fitting.
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import os
os.chdir(ROOT)

from src.event_inventory import MAX_CODES
from v3_oof import results

ID = "V514"
OUT = results / ID
FEEDS = {1: ROOT / "data/feed1_events.parquet", 2: ROOT / "data/feed2_events.parquet",
         3: ROOT / "data/feed3_events.parquet"}
STARTS = pd.date_range("2025-03-01", periods=3, freq="3MS")


def load_matrix(feed):
    return sparse.load_npz(results / "V302" / f"feed{feed}.npz").tocsr()


def transition_pairs(feed, ids, avail_ms):
    """Ordered per-match sequences -> bigram pairs with match row per pair."""
    pf = pq.ParquetFile(FEEDS[feed])
    id_index = pd.Index(ids)
    chunks = []
    for batch in pf.iter_batches(batch_size=2_000_000, columns=["match_id", "event", "event_time"]):
        mid = batch.column("match_id").to_numpy(zero_copy_only=False)
        row = id_index.get_indexer(mid)
        keep = row >= 0
        if not keep.any():
            continue
        d = batch.take(np.flatnonzero(keep)).to_pandas()
        r = row[keep]
        t = pd.to_datetime(d.event_time, utc=True, errors="coerce").astype("int64").to_numpy() // 10 ** 6
        gate = np.isfinite(t) & (t < avail_ms[r])
        d, r, t = d[gate], r[gate], t[gate]
        if not len(d):
            continue
        codes = pd.factorize(d.event)[0].astype(np.int64)
        chunks.append((r, t, codes))
    if not chunks:
        return np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, np.int32)
    r = np.concatenate([c[0] for c in chunks])
    t = np.concatenate([c[1] for c in chunks]).astype(np.int64)
    codes = np.concatenate([c[2] for c in chunks])
    valid = codes >= 0
    r, t, codes = r[valid], t[valid], codes[valid]
    key = r.astype(np.int64) * (2 ** 42) + t
    order = np.argsort(key, kind="stable")
    rs, cs = r[order], codes[order]
    same = rs[1:] == rs[:-1]
    ta, tb = cs[:-1][same], cs[1:][same]
    tm = rs[:-1][same]
    return ta.astype(np.int32), tb.astype(np.int32), tm.astype(np.int32)


def main():
    start = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(results / "V302/matches.parquet")
    if not d.match_id.is_unique:
        raise ValueError("Duplicate match IDs")
    ids = d.match_id.to_numpy()
    avail_ms = pd.to_datetime(d.availability_time, utc=True).astype("int64").to_numpy() // 10 ** 6
    kick_ms = pd.to_datetime(d.kickoff_utc, utc=True).dt.tz_convert('UTC').dt.tz_localize(None).astype('datetime64[ns]').astype('int64').to_numpy() // 10**6
    fold_ms = [int(pd.Timestamp(c).value // 10**6) for c in STARTS]
    report = {"feeds": {}}
    rows = []
    for feed in FEEDS:
        matrix = load_matrix(feed)
        if matrix.shape[0] != len(ids):
            raise ValueError("Matrix row mismatch")
        per_match = np.asarray(matrix.sum(axis=1)).ravel()
        agg = sparse.csr_matrix((np.ones(MAX_CODES * 3),
                                 (np.arange(MAX_CODES * 3), np.tile(np.arange(MAX_CODES), 3))),
                                shape=(MAX_CODES * 3, MAX_CODES))
        code_by_match = (matrix @ agg).tocsr()
        ta, tb, tm = transition_pairs(feed, ids, avail_ms)
        for fold, cutoff in enumerate(STARTS, 1):
            train = d.availability_time.to_numpy('datetime64[ns]') < np.datetime64(pd.Timestamp(cutoff))
            lo, hi = fold_ms[fold-1], int((pd.Timestamp(cutoff) + pd.DateOffset(months=3)).value // 10**6)
            test = ((kick_ms >= lo) & (kick_ms < hi) & d.is_core_match.to_numpy())
            vocab = np.flatnonzero(np.asarray(code_by_match[train].sum(axis=0)).ravel() > 0)
            vocab128 = vocab[:128]
            in_vocab = np.zeros(MAX_CODES, bool)
            in_vocab[vocab] = True
            eval_counts = np.asarray(code_by_match[test].sum(axis=0)).ravel()
            total_eval_events = int(eval_counts.sum())
            oov = int(eval_counts[~in_vocab].sum())
            coverage = float((per_match[test] > 0).mean())
            train_totals = np.asarray(code_by_match[train].sum(axis=0)).ravel().astype(float)
            top = np.argsort(-train_totals)[:100]
            if train_totals[top].sum() > 0 and eval_counts[top].sum() > 0:
                corr = float(np.corrcoef(train_totals[top] / train_totals[top].sum(),
                                         eval_counts[top].astype(float) / eval_counts[top].sum())[0, 1])
            else:
                corr = float("nan")
            in128 = np.zeros(MAX_CODES, bool)
            in128[vocab128] = True
            keep = in128[ta] & in128[tb]
            ta_k, tb_k, tm_k = ta[keep], tb[keep], tm[keep]
            remap = np.full(MAX_CODES, -1, np.int64)
            remap[vocab128] = np.arange(len(vocab128))
            ia, ib = remap[ta_k], remap[tb_k]
            tr_mask = train[tm_k]
            ev_mask = test[tm_k]
            dim = len(vocab128)
            b_tr = np.bincount(ia[tr_mask] * dim + ib[tr_mask], minlength=dim * dim).reshape(dim, dim).astype(float)
            b_ev = np.bincount(ia[ev_mask] * dim + ib[ev_mask], minlength=dim * dim).reshape(dim, dim).astype(float)
            p_tr = b_tr / max(b_tr.sum(), 1.0)
            p_ev = b_ev / max(b_ev.sum(), 1.0)
            trans_div = float(np.linalg.norm(p_tr - p_ev))
            rows.append({"feed": feed, "fold": fold, "vocab_size": int(len(vocab)),
                         "coverage_eval": round(coverage, 6),
                         "oov_share": round(oov / max(total_eval_events, 1), 6),
                         "top100_freq_corr": round(corr, 4) if np.isfinite(corr) else np.nan,
                         "transition_l2": round(trans_div, 6),
                         "eval_events": total_eval_events,
                         "train_transitions": int(tr_mask.sum()), "eval_transitions": int(ev_mask.sum())})
        report["feeds"][str(feed)] = {"matrix_nonzero_matches": int((per_match > 0).sum()),
                                      "total_dev_events": int(per_match.sum()),
                                      "stored_transition_pairs": int(len(ta))}
        print("feed", feed, "done", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "feed_verification.csv", index=False)
    report.update({"table": "feed_verification.csv", "status": "completed",
                   "config": "configs/v514.json",
                   "limits": "event_time gate uses synthetic availability; provider semantics not shared between feeds; "
                             "transition divergence over first-128 train vocabulary; diagnostic only"})
    (OUT / "run_status.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    log = ROOT / "experiments/experiment_log.csv"
    with log.open(newline="") as f:
        r = csv.DictReader(f)
        existing = list(r)
        fields = r.fieldnames
    if not any(x["experiment_id"] == ID for x in existing):
        row = dict.fromkeys(fields, "")
        row.update(experiment_id=ID, hypothesis_id="V5-EVENTS", status="completed",
                   baseline_id=json.loads((results / "V302/leader.json").read_text()),
                   data_version="V302", validation_folds="diagnostic",
                   feature_set="feed verification with train-only vocab", model="diagnostic", seed="42",
                   fit_policy="no model fitting", runtime_seconds=str(time.perf_counter() - start),
                   artifact="experiments/results/V514/run_status.json",
                   notes="train-only vocab; per-feed coverage, OOV, frequency stability, transition L2; synthetic availability gate")
        with log.open("a", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writerow(row)
    import subprocess
    subprocess.run([sys.executable, str(ROOT / "scripts/update_metrics_summary.py")], check=True)


if __name__ == "__main__":
    main()
