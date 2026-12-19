"""Neutral event timing and zone summaries for released match histories."""
import re
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse
from src.event_inventory import MAX_CODES

VERSION = "e020-v2"
PHASES = 7
ZONES = 64
SCALARS = ("events", "minute_valid", "gap_n", "gap_sum", "gap_sq_sum",
           "zone_events", "zone_pairs", "zone_changes")


def parse_minute(values):
    """Parse literal MM:SS; no inference about period or stoppage time."""
    labels, unique = pd.factorize(values)
    parsed = np.full(len(unique), -1, dtype=np.int64)
    for i, value in enumerate(unique):
        m = re.fullmatch(r"(\d{1,3}):([0-5]\d)", str(value))
        if m:
            parsed[i] = int(m[1])*60 + int(m[2])
    out = np.full(len(labels), -1, dtype=np.int64)
    ok = labels >= 0
    out[ok] = parsed[labels[ok]]
    return out


def parse_codes(values, prefix, limit):
    labels, unique = pd.factorize(values)
    parsed = np.full(len(unique), -1, dtype=np.int64)
    for i, value in enumerate(unique):
        m = re.fullmatch(prefix + r"(\d+)", str(value))
        if m and int(m[1]) < limit:
            parsed[i] = int(m[1])
    out = np.full(len(labels), -1, dtype=np.int64)
    ok = labels >= 0
    out[ok] = parsed[labels[ok]]
    return out


def count_matrix(rows, cols, shape):
    if not len(rows):
        return sparse.csr_matrix(shape, dtype=np.int64)
    flat, counts = np.unique(rows.astype(np.int64)*shape[1]+cols, return_counts=True)
    return sparse.csr_matrix((counts, (flat//shape[1], flat%shape[1])), shape=shape)


def summarize_batch(d, rows, n, spatial):
    """Input contains complete matches. Ties never create ordered transitions."""
    minute = parse_minute(d.minute)
    code = parse_codes(d.event, "event", MAX_CODES)
    phase = np.where(minute >= 0, np.minimum(minute//900, PHASES-1), -1)
    zone = parse_codes(d.zone, "zone", ZONES) if spatial else np.full(len(d), -1)
    valid = (code >= 0) & (phase >= 0)
    cp = count_matrix(rows[valid], code[valid]*PHASES+phase[valid], (n, MAX_CODES*PHASES))
    valid_z = (code >= 0) & (zone >= 0)
    cz = count_matrix(rows[valid_z], code[valid_z]*ZONES+zone[valid_z], (n, MAX_CODES*ZONES))
    zh = count_matrix(rows[zone >= 0], zone[zone >= 0], (n, ZONES))
    ph = count_matrix(rows[phase >= 0], phase[phase >= 0], (n, PHASES))
    scalar = np.zeros((n, len(SCALARS)), dtype=float)
    for col, mask in ((0, np.ones(len(d), dtype=bool)), (1, minute >= 0), (5, zone >= 0)):
        scalar[:, col] = np.bincount(rows[mask], minlength=n)
    time = pd.to_datetime(d.event_time, utc=True).to_numpy(dtype="datetime64[ms]").astype("int64")
    order = np.lexsort((time, rows))
    rr, tt, zz = rows[order], time[order], zone[order]
    if len(rr) > 1:
        start = np.r_[0, np.flatnonzero((rr[1:] != rr[:-1]) | (tt[1:] != tt[:-1]))+1]
        gr, gt = rr[start], tt[start]
        delta = np.diff(gt)/1000.
        ok = (gr[1:] == gr[:-1]) & (delta > 0) & (delta <= 300)
        dest, gap = gr[1:][ok], delta[ok]
        for col, weights in ((2, None), (3, gap), (4, gap*gap)):
            scalar[:, col] = np.bincount(dest, weights=weights, minlength=n)
        if spatial:
            lo = np.minimum.reduceat(np.where(zz >= 0, zz, ZONES), start)
            hi = np.maximum.reduceat(zz, start)
            single = (lo == hi) & (hi >= 0) & (hi < ZONES)
            pair = ok & single[1:] & single[:-1]
            dest = gr[1:][pair]
            scalar[:, 6] = np.bincount(dest, minlength=n)
            scalar[:, 7] = np.bincount(dest, weights=(hi[1:][pair] != hi[:-1][pair]), minlength=n)
    return cp, cz, zh, ph, scalar


def scan_spatiotemporal(path, matches, *, spatial=False, batch_size=1_000_000):
    """Scan once, carrying the last match across batch boundaries."""
    ids = pd.Index(matches.match_id)
    if not ids.is_unique:
        raise ValueError("Duplicate matches")
    avail = pd.to_datetime(matches.availability_time, utc=True).to_numpy(dtype="datetime64[ms]").astype("int64")
    n = len(ids)
    shapes = [(n, MAX_CODES*PHASES), (n, MAX_CODES*ZONES), (n, ZONES), (n, PHASES)]
    matrices = [sparse.csr_matrix(s, dtype=np.int64) for s in shapes]
    scalars = np.zeros((n, len(SCALARS)))
    audit = {"scanned": 0, "retained": 0, "complete_matches": 0}
    carry = None
    closed = np.zeros(n, dtype=bool)
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=batch_size, columns=["match_id", "event", "minute", "zone", "event_time"]):
        audit["scanned"] += batch.num_rows
        row = ids.get_indexer(batch.column("match_id").to_numpy(zero_copy_only=False))
        keep = np.flatnonzero(row >= 0)
        if not len(keep):
            continue
        d = batch.take(keep).to_pandas()
        rows = row[keep]
        time = pd.to_datetime(d.event_time, utc=True).to_numpy(dtype="datetime64[ms]").astype("int64")
        gate = d.event_time.notna().to_numpy() & (time < avail[rows])
        d, rows = d.loc[gate].copy(), rows[gate]
        audit["retained"] += len(rows)
        if not len(rows):
            continue
        d["_row"] = rows
        if carry is not None:
            d = pd.concat([carry, d], ignore_index=True)
            rows = d["_row"].to_numpy()
        runs = rows[np.r_[True, rows[1:] != rows[:-1]]]
        if len(np.unique(runs)) != len(runs) or closed[runs].any():
            raise ValueError("Event file is not contiguous by match")
        split = np.flatnonzero(rows != rows[-1])
        if not len(split):
            carry = d
            continue
        cut = split[-1]+1
        complete, carry = d.iloc[:cut], d.iloc[cut:].copy()
        rr = complete["_row"].to_numpy()
        finished = np.unique(rr)
        closed[finished] = True
        audit["complete_matches"] += len(finished)
        parts = summarize_batch(complete, rr, n, spatial)
        for i in range(4):
            matrices[i] += parts[i]
        scalars[finished] = parts[4][finished]
    if carry is not None:
        rr = carry["_row"].to_numpy()
        parts = summarize_batch(carry, rr, n, spatial)
        for i in range(4):
            matrices[i] += parts[i]
        finished = np.unique(rr)
        scalars[finished] = parts[4][finished]
        audit["complete_matches"] += len(finished)
    return matrices, scalars, audit


def match_blocks(matrices, scalars, codes, *, spatial, zones=(), interaction_codes=()):
    """Convert neutral per-match summaries into bounded time/zone features."""
    cp, cz, zh, ph = matrices
    def proportions(m):
        a = m.toarray().astype(np.float32)
        total = a.sum(axis=1, keepdims=True)
        return np.divide(a, total, out=np.full_like(a, np.nan), where=total > 0)
    phase = proportions(ph)
    n = len(scalars)
    gap_n, gap_sum, gap_sq = scalars[:,2], scalars[:,3], scalars[:,4]
    mean = np.divide(gap_sum, gap_n, out=np.full(n, np.nan), where=gap_n > 0)
    var = np.divide(gap_sq, gap_n, out=np.full(n, np.nan), where=gap_n > 0) - mean**2
    cv = np.divide(np.sqrt(np.maximum(var, 0)), mean, out=np.full(n, np.nan), where=mean > 0)
    pace = np.divide(scalars[:,0], gap_sum, out=np.full(n, np.nan), where=gap_sum > 0)
    valid_fraction = np.divide(scalars[:,1], scalars[:,0], out=np.full(n, np.nan), where=scalars[:,0] > 0)
    time = np.column_stack([phase, mean, cv, pace, valid_fraction])
    phase_cols = (np.asarray(interaction_codes, dtype=int)[:,None]*PHASES + np.arange(PHASES)).ravel()
    code_phase = cp[:, phase_cols].toarray().astype(np.float32)
    denom = scalars[:,1,None]
    code_phase = np.divide(code_phase, denom, out=np.full_like(code_phase, np.nan), where=denom > 0)
    blocks = {"time": time.astype(np.float32), "code_phase": code_phase}
    if spatial:
        all_zone = proportions(zh)
        entropy = -np.nansum(np.where(all_zone > 0, all_zone*np.log(np.maximum(all_zone, 1e-12)), 0), axis=1)
        zone = all_zone[:, list(zones)]
        entropy[scalars[:,5] == 0] = np.nan
        change = np.divide(scalars[:,7], scalars[:,6], out=np.full(n, np.nan), where=scalars[:,6] > 0)
        zone_cols = (np.asarray(interaction_codes, dtype=int)[:,None]*ZONES + np.asarray(zones, dtype=int)).ravel()
        code_zone = cz[:, zone_cols].toarray().astype(np.float32)
        denom = scalars[:,5,None]
        code_zone = np.divide(code_zone, denom, out=np.full_like(code_zone, np.nan), where=denom > 0)
        blocks.update(zone=np.column_stack([zone, entropy, change]).astype(np.float32), code_zone=code_zone)
    return blocks


def lagged_numeric(matches, values, names):
    """Team means of observed historical values, with per-column missing masks."""
    t = pd.to_datetime(matches.kickoff_utc).to_numpy(dtype="datetime64[ns]").astype("int64")
    a = pd.to_datetime(matches.availability_time).to_numpy(dtype="datetime64[ns]").astype("int64")
    if (a <= t).any() or len(values) != len(matches):
        raise ValueError("Invalid history")
    n, k = values.shape
    home, away = matches.home_team_id.to_numpy(), matches.away_team_id.to_numpy()
    app = pd.DataFrame({"team": np.concatenate([home, away]), "row": np.tile(np.arange(n), 2),
                        "side": np.repeat([0,1], n)})
    out = np.full((n,2,k), np.nan, dtype=np.float32)
    for _, g in app.groupby("team", sort=False):
        r, s = g.row.to_numpy(), g.side.to_numpy()
        order = np.argsort(a[r], kind="stable")
        hist = r[order]
        pos = np.searchsorted(a[hist], t[r], side="left")
        vals = values[hist]
        valid = np.isfinite(vals)
        sums = np.vstack([np.zeros((1,k), dtype=np.float32), np.cumsum(np.where(valid, vals, 0), axis=0)])
        counts = np.vstack([np.zeros((1,k), dtype=np.int64), np.cumsum(valid, axis=0)])
        out[r,s] = np.divide(sums[pos], counts[pos], out=np.full((len(r),k), np.nan, dtype=np.float32),
                             where=counts[pos] > 0)
    return pd.DataFrame(out.reshape(n,-1), index=pd.Index(matches.match_id, name="match_id"),
                        columns=[f"{side}_{name}" for side in ("home", "away") for name in names])


def scan_partitioned(path, matches, *, spatial=False, batch_size=1_000_000, buckets=64, temp_dir=None):
    """Handle non-contiguous match rows using temporary match partitions."""
    import tempfile
    from pathlib import Path
    import pyarrow as pa
    ids = pd.Index(matches.match_id)
    if not ids.is_unique or buckets < 1:
        raise ValueError("Invalid partition inputs")
    avail = pd.to_datetime(matches.availability_time, utc=True).to_numpy(dtype="datetime64[ms]").astype("int64")
    n = len(ids)
    shapes = [(n, MAX_CODES*PHASES), (n, MAX_CODES*ZONES), (n, ZONES), (n, PHASES)]
    matrices = [sparse.csr_matrix(s, dtype=np.int64) for s in shapes]
    scalars = np.zeros((n, len(SCALARS)))
    audit = {"scanned": 0, "retained": 0, "complete_matches": 0, "partitioned": True}
    with tempfile.TemporaryDirectory(dir=temp_dir) as tmp:
        writers = {}
        pf = pq.ParquetFile(path)
        try:
            for batch in pf.iter_batches(batch_size=batch_size, columns=["match_id","event","minute","zone","event_time"]):
                audit["scanned"] += batch.num_rows
                rows = ids.get_indexer(batch.column("match_id").to_numpy(zero_copy_only=False))
                keep = np.flatnonzero(rows >= 0)
                if not len(keep):
                    continue
                table = pa.Table.from_batches([batch.take(keep)])
                times = pd.to_datetime(table["event_time"].to_pandas(), utc=True)
                ms = times.to_numpy(dtype="datetime64[ms]").astype("int64")
                gate = times.notna().to_numpy() & (ms < avail[rows[keep]])
                table, rr = table.filter(pa.array(gate)), rows[keep][gate]
                if not len(rr):
                    continue
                audit["retained"] += len(rr)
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
            parts = summarize_batch(d, rows, n, spatial)
            for i in range(4):
                matrices[i] += parts[i]
            unique = np.unique(rows)
            scalars[unique] = parts[4][unique]
            audit["complete_matches"] += len(unique)
    return matrices, scalars, audit
