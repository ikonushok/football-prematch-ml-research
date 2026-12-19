"""Streaming neutral event summaries and train-only code diagnostics."""
from pathlib import Path
import hashlib
import re
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse

VERSION = "e019-v2"
MAX_CODES = 1024


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summary_key(path, matches):
    h = hashlib.sha256(pd.util.hash_pandas_object(
        matches[["match_id", "kickoff_utc", "availability_time"]], index=False).to_numpy().tobytes()).hexdigest()
    return {"version": VERSION, "source_sha256": file_hash(path), "matches_sha256": h,
            "max_codes": MAX_CODES, "gate": "event_time < synthetic availability"}


def scan_events(path, matches, batch_size=1_000_000):
    """Return CSR counts [match, code*3+side], side home/away/unknown."""
    ids = pd.Index(matches.match_id)
    if not ids.is_unique:
        raise ValueError("Duplicate matches")
    avail = pd.to_datetime(matches.availability_time, utc=True).to_numpy(dtype="datetime64[ms]").astype("int64")
    pf = pq.ParquetFile(path)
    cols = ["match_id", "event", "side", "event_time", "seq", "period", "zone", "clock_time"]
    matrix = sparse.csr_matrix((len(ids), MAX_CODES * 3), dtype=np.int64)
    audit = dict(scanned=0, development_rows=0, retained=0, after_gate=0, invalid_code=0,
                 missing_side=0, nonstandard_side=0, seq_present=0, period_present=0,
                 zone_present=0, clock_equal=0, adjacent_same_match=0, adjacent_time_ties=0,
                 adjacent_time_reversals=0, duplicate_signatures_within_batch=0)
    for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
        audit["scanned"] += batch.num_rows
        mid = batch.column("match_id").to_numpy(zero_copy_only=False)
        row = ids.get_indexer(mid)
        keep = np.flatnonzero(row >= 0)
        if not len(keep):
            continue
        d = batch.take(keep).to_pandas()
        r = row[keep]
        audit["development_rows"] += len(d)
        time = pd.to_datetime(d.event_time, utc=True).to_numpy(dtype="datetime64[ms]").astype("int64")
        gate = d.event_time.notna().to_numpy() & (time < avail[r])
        audit["after_gate"] += int((~gate).sum())
        d, r, time = d.loc[gate].reset_index(drop=True), r[gate], time[gate]
        if d.empty:
            continue
        labels, unique = pd.factorize(d.event)
        parsed = np.full(len(unique), -1, dtype=int)
        for i, label in enumerate(unique):
            m = re.fullmatch(r"event(\d+)", str(label))
            if m and int(m.group(1)) < MAX_CODES:
                parsed[i] = int(m.group(1))
        codes = np.full(len(d), -1, dtype=int)
        ok = labels >= 0
        codes[ok] = parsed[labels[ok]]
        side = pd.Categorical(d.side, categories=["home", "away"]).codes.astype(int)
        audit["missing_side"] += int(d.side.isna().sum())
        audit["nonstandard_side"] += int(((side < 0) & d.side.notna().to_numpy()).sum())
        side[side < 0] = 2
        audit["invalid_code"] += int((codes < 0).sum())
        for field in ("seq", "period", "zone"):
            audit[field + "_present"] += int(d[field].notna().sum())
        audit["clock_equal"] += int((d.event_time.notna() & d.event_time.eq(d.clock_time)).sum())
        same = r[1:] == r[:-1]
        delta = np.diff(time)
        audit["adjacent_same_match"] += int(same.sum())
        audit["adjacent_time_ties"] += int((same & (delta == 0)).sum())
        audit["adjacent_time_reversals"] += int((same & (delta < 0)).sum())
        audit["duplicate_signatures_within_batch"] += int(d.duplicated(
            ["match_id", "event", "side", "event_time", "seq"]).sum())
        valid = codes >= 0
        audit["retained"] += int(valid.sum())
        flat = r[valid] * (MAX_CODES * 3) + codes[valid] * 3 + side[valid]
        keys, counts = np.unique(flat, return_counts=True)
        chunk = sparse.csr_matrix((counts, (keys // (MAX_CODES*3), keys % (MAX_CODES*3))), shape=matrix.shape)
        matrix += chunk
    return matrix, audit


def code_totals(matrix):
    return matrix[:, 0::3] + matrix[:, 1::3] + matrix[:, 2::3]


def support(matrix, rows):
    return np.asarray((code_totals(matrix[rows]) > 0).sum(axis=0)).ravel()


def conditional_mi(matrix, rows, matches, max_rows=30000):
    """Discrete MI conditional on frequent leagues, on early training rows only."""
    from src.domain_adaptation import stable_sample
    if len(rows) > max_rows:
        rows = np.sort(stable_sample(pd.Index(rows), max_rows / len(rows)).to_numpy())
    totals = code_totals(matrix[rows]).tocsc()
    d = matches.iloc[rows]
    covered = np.asarray(totals.sum(axis=1)).ravel() > 0
    d = d.iloc[np.flatnonzero(covered)]
    totals = totals[covered].tocsc()
    if not len(d):
        return np.zeros(MAX_CODES)
    top = set(d.league_id.value_counts().head(10).index)
    league = pd.Categorical(d.league_id.where(d.league_id.isin(top), -1)).codes.astype(int)
    league = np.maximum(league, 0)
    _, league = np.unique(league, return_inverse=True)
    nl = int(league.max()) + 1
    scores = np.zeros(MAX_CODES)
    for target in ("home_goals_90", "away_goals_90", "home_corners_90", "away_corners_90"):
        y = d[target].to_numpy(dtype=float)
        ok = np.isfinite(y) & (y >= 0)
        if not ok.any():
            continue
        yy = np.minimum(y[ok].astype(int), 6)
        ll = league[ok]
        for code in np.flatnonzero(np.asarray((totals > 0).sum(axis=0)).ravel()):
            x = np.asarray(totals[:, code].toarray()).ravel()[ok]
            xx = np.digitize(x, [1, 2, 4, 8, 16, 32])
            joint = np.bincount((ll*7+xx)*7+yy, minlength=nl*49).reshape(nl, 7, 7).astype(float)
            nx = joint.sum(axis=2, keepdims=True)
            ny = joint.sum(axis=1, keepdims=True)
            nn = joint.sum(axis=(1,2), keepdims=True)
            mask = joint > 0
            ratio = np.divide(joint * nn, nx*ny, out=np.ones_like(joint), where=mask)
            scores[code] += (joint[mask] * np.log(ratio[mask])).sum() / len(yy) / 4
    return scores


def associations(matrix, rows, matches, codes):
    """Pearson side-count correlations on covered, labeled training matches."""
    total = code_totals(matrix[rows])
    covered = np.asarray(total.sum(axis=1)).ravel() > 0
    d = matches.iloc[rows].iloc[np.flatnonzero(covered)]
    m = matrix[rows][covered]
    out = {}
    for side, offset in (("home", 0), ("away", 1)):
        x = m[:, np.asarray(codes)*3+offset].tocsr()
        for kind in ("goals", "corners"):
            y = d[f"{side}_{kind}_90"].to_numpy(dtype=float)
            ok = np.isfinite(y)
            xx, yy = x[ok], y[ok]
            n = len(yy)
            if not n:
                continue
            sx = np.asarray(xx.sum(axis=0)).ravel()
            sx2 = np.asarray(xx.multiply(xx).sum(axis=0)).ravel()
            xy = np.asarray(xx.T @ yy).ravel()
            den = np.sqrt(np.maximum(0, sx2-sx*sx/n) * max(0, (yy*yy).sum()-yy.sum()**2/n))
            corr = np.divide(xy-sx*yy.sum()/n, den, out=np.zeros_like(den), where=den > 0)
            out[f"{side}_{kind}"] = {"n": n, "correlation": corr.tolist()}
    return out


def lagged_profiles(matches, matrix, codes, side_aware=False):
    """Expanding team means from strictly released matches, E006-style."""
    n, k = len(matches), len(codes)
    t = pd.to_datetime(matches.kickoff_utc).to_numpy(dtype="datetime64[ns]").astype("int64")
    a = pd.to_datetime(matches.availability_time).to_numpy(dtype="datetime64[ns]").astype("int64")
    if (a <= t).any():
        raise ValueError("Invalid availability")
    codes = np.asarray(codes, dtype=int)
    cols = (codes[:,None]*3 + np.arange(3)).ravel()
    selected = matrix[:, cols].tocsr()
    covered = np.asarray(matrix.sum(axis=1)).ravel() > 0
    home, away = matches.home_team_id.to_numpy(), matches.away_team_id.to_numpy()
    app = pd.DataFrame({"team": np.concatenate([home, away]), "row": np.tile(np.arange(n), 2),
                        "side": np.repeat([0,1], n)})
    width = k * (2 if side_aware else 1)
    output = np.full((n, 2, width), np.nan, dtype=np.float32)
    for _, group in app.groupby("team", sort=False):
        rows, sides = group.row.to_numpy(), group.side.to_numpy()
        valid = np.flatnonzero(covered[rows])
        valid = valid[np.argsort(a[rows[valid]], kind="stable")]
        hr, hs = rows[valid], sides[valid]
        pos = np.searchsorted(a[hr], t[rows], side="left")
        if not len(hr):
            continue
        arr = selected[hr].toarray().reshape(len(hr), k, 3).astype(np.float32)
        if side_aware:
            own = np.where(hs[:,None] == 0, arr[:,:,0], arr[:,:,1])
            other = np.where(hs[:,None] == 0, arr[:,:,1], arr[:,:,0])
            vals = np.concatenate([own, other], axis=1)
        else:
            vals = arr.sum(axis=2)
        sums = np.vstack([np.zeros((1,width), dtype=np.float32), np.cumsum(vals, axis=0)])
        avg = np.divide(sums[pos], pos[:,None], out=np.full((len(rows),width), np.nan, dtype=np.float32),
                        where=pos[:,None] > 0)
        output[rows, sides] = avg
    names = [f"event{c}" for c in codes]
    if side_aware:
        names = [f"{s}_{c}" for s in ("own", "opp") for c in names]
    return pd.DataFrame(output.reshape(n,-1), index=pd.Index(matches.match_id, name="match_id"),
                        columns=[f"{s}_{c}" for s in ("home", "away") for c in names])
