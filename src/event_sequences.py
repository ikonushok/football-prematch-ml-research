"""Neutral event sequences with conservative ordering and boundary checks."""
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import sparse
from src.event_spatiotemporal import parse_codes, count_matrix
from src.event_inventory import MAX_CODES

B = MAX_CODES
VERSION = "e021-v2"


def summarize_sequences(d, rows, n):
    code = parse_codes(d.event, "event", B)
    side = pd.Categorical(d.side, categories=["home","away"]).codes.astype(int)
    period = pd.factorize(d.period)[0]
    seq = pd.to_numeric(d.seq, errors="coerce").to_numpy(dtype=float)
    t = pd.to_datetime(d.event_time, utc=True).to_numpy(dtype="datetime64[ms]").astype("int64")
    # Trust sequence numbers only for matches with complete, unique, time-consistent values.
    order = np.lexsort((np.nan_to_num(seq, nan=-1), rows))
    rr, ss, tt = rows[order], seq[order], t[order]
    same = rr[1:] == rr[:-1]
    bad = np.zeros(n, dtype=bool)
    bad[rr[~np.isfinite(ss)]] = True
    bad[rr[1:][same & ((ss[1:] == ss[:-1]) | (tt[1:] < tt[:-1]))]] = True
    use_seq = ~bad
    # Within each match, fallback to timestamp ordering when sequence is unreliable.
    key = np.where(use_seq[rows], np.nan_to_num(seq, nan=0), t.astype(float))
    order = np.lexsort((key, rows))
    r, c, s, p, tm = rows[order], code[order], side[order], period[order], t[order]
    reliable = use_seq[r]
    # Timestamp ties in fallback mode are ambiguous, including their neighbours.
    tied = np.zeros(len(r), dtype=bool)
    eq = (r[1:] == r[:-1]) & (tm[1:] == tm[:-1]) & ~reliable[1:]
    tied[1:] |= eq
    tied[:-1] |= eq
    gap = np.diff(tm)/1000.
    pair = ((r[1:] == r[:-1]) & (c[1:] >= 0) & (c[:-1] >= 0) &
            ~tied[1:] & ~tied[:-1] & (gap >= 0) & (gap <= 30) &
            ((p[1:] == p[:-1]) | (p[1:] < 0) | (p[:-1] < 0)))
    # Zero gaps require verified sequence numbers.
    pair &= (gap > 0) | reliable[1:]
    pr = r[1:][pair]
    pc = c[:-1][pair]*B + c[1:][pair]
    same_side = pair & (s[1:] >= 0) & (s[1:] == s[:-1])
    tri = pair[1:] & pair[:-1]
    tr = r[2:][tri]
    tc = (c[:-2][tri]*B+c[1:-1][tri])*B+c[2:][tri]
    mats = [count_matrix(pr, pc, (n,B**2)),
            count_matrix(tr, tc, (n,B**3)),
            count_matrix(r[1:][same_side], (c[:-1][same_side]*B+c[1:][same_side]), (n,B**2))]
    scalar = np.zeros((n,7), dtype=float)
    scalar[:,0] = np.bincount(rows, minlength=n)
    scalar[:,1] = np.bincount(pr, minlength=n)
    scalar[:,2] = np.bincount(pr, weights=gap[pair], minlength=n)
    scalar[:,3] = np.bincount(pr, weights=gap[pair]**2, minlength=n)
    scalar[:,4] = np.bincount(pr, weights=(c[1:][pair] == c[:-1][pair]), minlength=n)
    scalar[:,5] = np.bincount(rows[use_seq[rows]], minlength=n)
    scalar[:,6] = np.bincount(r[tied], minlength=n)
    return mats, scalar


def scan_sequences(path, matches, temp_dir, batch_size=1_000_000, buckets=64):
    ids = pd.Index(matches.match_id)
    if not ids.is_unique:
        raise ValueError("Duplicate matches")
    avail = pd.to_datetime(matches.availability_time, utc=True).to_numpy(dtype="datetime64[ms]").astype("int64")
    n = len(ids)
    mats = [sparse.csr_matrix((n, k), dtype=np.int64) for k in (B**2,B**3,B**2)]
    scalar = np.zeros((n,7))
    with tempfile.TemporaryDirectory(dir=temp_dir) as tmp:
        writers = {}
        try:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size,
                    columns=["match_id","event","side","period","seq","event_time"]):
                rows = ids.get_indexer(batch.column("match_id").to_numpy(zero_copy_only=False))
                keep = np.flatnonzero(rows >= 0)
                if not len(keep):
                    continue
                table = pa.Table.from_batches([batch.take(keep)])
                times = pd.to_datetime(table["event_time"].to_pandas(), utc=True)
                gate = times.notna().to_numpy() & (times.to_numpy(dtype="datetime64[ms]").astype("int64") < avail[rows[keep]])
                table, rr = table.filter(pa.array(gate)), rows[keep][gate]
                if not len(rr):
                    continue
                table = table.append_column("_row", pa.array(rr))
                bucket = rr % buckets
                for b in np.unique(bucket):
                    part = table.take(pa.array(np.flatnonzero(bucket == b)))
                    if int(b) not in writers:
                        writers[int(b)] = pq.ParquetWriter(Path(tmp)/f"{b}.parquet", part.schema, compression="zstd")
                    writers[int(b)].write_table(part)
        finally:
            for writer in writers.values():
                writer.close()
        for b in sorted(writers):
            d = pd.read_parquet(Path(tmp)/f"{b}.parquet")
            rows = d["_row"].to_numpy()
            parts, stats = summarize_sequences(d, rows, n)
            for i in range(3):
                mats[i] += parts[i]
            unique = np.unique(rows)
            scalar[unique] = stats[unique]
    return mats, scalar


def select_ngrams(matrix, train_rows, limit=30, min_support=100):
    indices, counts = np.unique(matrix[train_rows].indices, return_counts=True)
    order = np.lexsort((indices, -counts))
    return indices[order][counts[order] >= min_support][:limit]


def take_codes(matrix, codes):
    """Select sparse columns without allocating an array of size B**3."""
    codes = np.asarray(codes)
    if not len(codes):
        return sparse.csr_matrix((matrix.shape[0], 0), dtype=matrix.dtype)
    order = np.argsort(codes)
    sorted_codes = codes[order]
    pos = np.searchsorted(sorted_codes, matrix.indices)
    valid = pos < len(codes)
    valid[valid] &= sorted_codes[pos[valid]] == matrix.indices[valid]
    rows = np.repeat(np.arange(matrix.shape[0]), np.diff(matrix.indptr))[valid]
    return sparse.csr_matrix((matrix.data[valid], (rows, order[pos[valid]])),
                             shape=(matrix.shape[0], len(codes)))


def sequence_values(mats, scalar, selected):
    blocks = {}
    for name, mat, codes in zip(("bigram","trigram","same_side"), mats, selected):
        if not len(codes):
            continue
        x = take_codes(mat, codes).toarray().astype(np.float32)
        denom = scalar[:,1,None]
        blocks[name] = np.divide(x, denom, out=np.full_like(x,np.nan), where=denom > 0)
    n = scalar[:,1]
    mean = np.divide(scalar[:,2], n, out=np.full(len(n),np.nan), where=n>0)
    var = np.divide(scalar[:,3], n, out=np.full(len(n),np.nan), where=n>0)-mean**2
    repeat = np.divide(scalar[:,4], n, out=np.full(len(n),np.nan), where=n>0)
    # Entropy of observed bigram distribution, including unselected pairs.
    mat = mats[0]
    total = np.asarray(mat.sum(axis=1)).ravel()
    entropy = np.full(len(n), np.nan)
    for r in np.flatnonzero(total):
        v = mat.data[mat.indptr[r]:mat.indptr[r+1]] / total[r]
        entropy[r] = -(v*np.log(v)).sum()
    blocks["tempo"] = np.column_stack([mean, np.sqrt(np.maximum(var,0)), repeat, entropy,
        np.divide(n,scalar[:,0],out=np.full(len(n),np.nan),where=scalar[:,0]>0)]).astype(np.float32)
    return blocks
