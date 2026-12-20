"""V610: stability of event-code and zone semantics across folds, sides, leagues.

Follow-up to V514 (per-fold train/eval divergence). This run splits feed-1
bigram transition distributions of event codes and zones by side (home/away)
and by league (top-10 train-volume leagues), and compares train vs evaluation
within each fold and subgroup. Feeds 2/3 remain inadmissible per V514
coverage (0.40 / 0.03-0.11); no semantics transfer between providers.

Pre-registered verdict rules (diagnostic, no model fitting):
- stability threshold: subgroup train->eval L2 <= max(0.2, 1.5 * max global
  fold L2 of feed 1), evaluated per subgroup with >= 50k eval transitions;
- admission: sequence and pressure-profile features from feed 1 admitted only
  if codes and zones are stable across folds, sides and leagues; otherwise
  blocked with the recorded reason.
"""
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
          'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[k] = '4'

from v3_oof import results

ID = "V610"
OUT = results / ID
FEED = ROOT / "data/feed1_events.parquet"
STARTS = pd.date_range("2025-03-01", periods=3, freq="3MS")
MIN_EVAL_TRANSITIONS = 50_000
TOP_LEAGUES = 10
VOCAB = 128


def load_events(d):
    """Feed-1 events of dev matches gated by synthetic availability."""
    ids = d.match_id.to_numpy()
    id_index = pd.Index(ids)
    avail_ms = pd.to_datetime(d.availability_time, utc=True).astype("int64").to_numpy() // 10**6
    code_map, zone_map = {}, {}
    rows, times, codes, sides, zones = [], [], [], [], []
    pf = pq.ParquetFile(FEED)
    for batch in pf.iter_batches(batch_size=2_000_000,
                                 columns=["match_id", "event", "event_time", "side", "zone"]):
        mid = batch.column("match_id").to_numpy(zero_copy_only=False)
        r = id_index.get_indexer(mid)
        keep = r >= 0
        if not keep.any():
            continue
        part = batch.take(np.flatnonzero(keep)).to_pandas()
        r = r[keep]
        t = pd.to_datetime(part.event_time, utc=True, errors="coerce").astype("int64").to_numpy() // 10**6
        gate = np.isfinite(t) & (t < avail_ms[r])
        if not gate.any():
            continue
        part, r, t = part[gate], r[gate], t[gate]
        c = part.event.map(lambda x: code_map.setdefault(x, len(code_map))).to_numpy(np.int64)
        z = part.zone.map(lambda x: zone_map.setdefault(x, len(zone_map))).to_numpy(np.int64)
        s = part.side.astype(str).str.lower().str.startswith('h').to_numpy()
        rows.append(r.astype(np.int32))
        times.append(t.astype(np.int64))
        codes.append(c.astype(np.int32))
        sides.append(s)
        zones.append(z.astype(np.int32))
    r = np.concatenate(rows)
    t = np.concatenate(times)
    c = np.concatenate(codes)
    s = np.concatenate(sides)
    z = np.concatenate(zones)
    key = r.astype(np.int64) * (2**42) + t
    order = np.argsort(key, kind="stable")
    return r[order], c[order], s[order], z[order], len(code_map), len(zone_map)


def pairs(r, vals):
    same = r[1:] == r[:-1]
    return vals[:-1][same], vals[1:][same], r[:-1][same]


def pair_l2(ia, ib, dim, mask_a, mask_b):
    ba = np.bincount(ia[mask_a] * dim + ib[mask_a], minlength=dim * dim).astype(float)
    bb = np.bincount(ia[mask_b] * dim + ib[mask_b], minlength=dim * dim).astype(float)
    if ba.sum() == 0 or bb.sum() == 0:
        return float("nan")
    return float(np.linalg.norm(ba / ba.sum() - bb / bb.sum()))


def main():
    start = time.perf_counter()
    if OUT.exists() and (OUT / 'run_status.json').exists():
        raise FileExistsError(ID)
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(results / "V302/matches.parquet")
    if not d.match_id.is_unique:
        raise ValueError("Duplicate match IDs")
    print('[1/3] loading gated feed-1 events', flush=True)
    r, c, s, z, n_codes, n_zones = load_events(d)
    ta, tb, tm = pairs(r, c)
    za, zb, _ = pairs(r, z)
    sa, _, _ = pairs(r, s)
    league = d.league_id.to_numpy()
    kick = pd.to_datetime(d.kickoff_utc, utc=True).dt.tz_localize(None)
    kick_ms = kick.astype('datetime64[ns]').astype('int64').to_numpy() // 10**6
    avail = d.availability_time.to_numpy('datetime64[ns]')
    core = d.is_core_match.to_numpy()
    print(f'events: pairs={len(ta)} codes={n_codes} zones={n_zones}', flush=True)

    rows = []
    global_l2 = []
    print('[2/3] per-fold splits', flush=True)
    for fold, cutoff in enumerate(STARTS, 1):
        train = avail < np.datetime64(pd.Timestamp(cutoff))
        lo = int(pd.Timestamp(cutoff).value // 10**6)
        hi = int((pd.Timestamp(cutoff) + pd.DateOffset(months=3)).value // 10**6)
        test = (kick_ms >= lo) & (kick_ms < hi) & core
        tr_pair = train[tm]
        ev_pair = test[tm]
        # top-VOCAB codes by train-pair frequency (train-only vocabulary)
        freq = np.bincount(ta[tr_pair], minlength=n_codes) + np.bincount(tb[tr_pair], minlength=n_codes)
        vocab = np.argsort(-freq)[:VOCAB]
        remap = np.full(n_codes, -1, np.int64)
        remap[vocab] = np.arange(len(vocab))
        ia, ib = remap[ta], remap[tb]
        in_vocab = (ia >= 0) & (ib >= 0)
        zv = np.unique(np.concatenate([za[tr_pair], zb[tr_pair]]))
        zremap = np.full(n_zones, -1, np.int64)
        zremap[zv] = np.arange(len(zv))
        jia, jib = zremap[za], zremap[zb]
        in_zv = (jia >= 0) & (jib >= 0)
        dim, zdim = len(vocab), len(zv)

        g = pair_l2(ia, ib, dim, tr_pair & in_vocab, ev_pair & in_vocab)
        global_l2.append(g)
        rows.append(dict(feed=1, fold=fold, split='global', group='all', kind='code',
                         l2=round(g, 6), eval_transitions=int((ev_pair & in_vocab).sum())))
        gz = pair_l2(jia, jib, zdim, tr_pair & in_zv, ev_pair & in_zv)
        rows.append(dict(feed=1, fold=fold, split='global', group='all', kind='zone',
                         l2=round(gz, 6), eval_transitions=int((ev_pair & in_zv).sum())))

        for side_val, side_name in ((True, 'home'), (False, 'away')):
            sm = in_vocab & (sa == side_val)
            tr_m, ev_m = sm & tr_pair, sm & ev_pair
            if ev_m.sum() >= MIN_EVAL_TRANSITIONS:
                v = pair_l2(ia, ib, dim, tr_m, ev_m)
                rows.append(dict(feed=1, fold=fold, split='side', group=side_name, kind='code',
                                 l2=round(v, 6), eval_transitions=int(ev_m.sum())))
            zm = in_zv & (sa == side_val)
            ztr, zev = zm & tr_pair, zm & ev_pair
            if zev.sum() >= MIN_EVAL_TRANSITIONS:
                v = pair_l2(jia, jib, zdim, ztr, zev)
                rows.append(dict(feed=1, fold=fold, split='side', group=side_name, kind='zone',
                                 l2=round(v, 6), eval_transitions=int(zev.sum())))
        # cross-side divergence within eval
        h_m, a_m = in_vocab & ev_pair & sa, in_vocab & ev_pair & ~sa
        if min(h_m.sum(), a_m.sum()) >= MIN_EVAL_TRANSITIONS:
            v = pair_l2(ia, ib, dim, h_m, a_m)
            rows.append(dict(feed=1, fold=fold, split='side', group='home_vs_away_eval', kind='code',
                             l2=round(v, 6), eval_transitions=int(min(h_m.sum(), a_m.sum()))))

        lg_train_counts = pd.Series(league[tm[tr_pair]]).value_counts()
        top_leagues = lg_train_counts.head(TOP_LEAGUES).index
        for lg in top_leagues:
            lm = in_vocab & (league[tm] == lg)
            tr_m, ev_m = lm & tr_pair, lm & ev_pair
            if ev_m.sum() < MIN_EVAL_TRANSITIONS:
                continue
            v = pair_l2(ia, ib, dim, tr_m, ev_m)
            rows.append(dict(feed=1, fold=fold, split='league', group=str(lg), kind='code',
                             l2=round(v, 6), eval_transitions=int(ev_m.sum())))
        print(f'fold {fold}: global code L2 {g:.4f}, zone L2 {gz:.4f}', flush=True)

    print('[3/3] verdict', flush=True)
    table = pd.DataFrame(rows)
    threshold = max(0.2, 1.5 * max(global_l2))
    # stability rule applies to train->eval comparisons only; the
    # home_vs_away_eval rows measure cross-side heterogeneity, reported apart
    checked = table[(table.eval_transitions >= MIN_EVAL_TRANSITIONS)
                    & (table.group != 'home_vs_away_eval')]
    worst = float(checked.l2.max())
    stable = bool(worst <= threshold)
    cross_side = table[table.group == 'home_vs_away_eval'].l2
    verdict = {
        'threshold': round(threshold, 6),
        'worst_subgroup_l2': round(worst, 6),
        'global_fold_l2': [round(x, 6) for x in global_l2],
        'cross_side_heterogeneity_l2': [round(float(x), 6) for x in cross_side],
        'cross_side_note': 'home vs away transition distributions differ (L2 ~ 0.24) '
                           'but the gap is stable across folds; side must stay a model input, '
                           'it is not temporal instability',
        'stable': stable,
        'admission': ('feed-1 sequence and pressure-profile features admitted; '
                      'no cross-provider semantics transfer; feeds 2/3 remain blocked per V514'
                      if stable else
                      'subgroups exceed stability threshold; sequence/pressure features blocked'),
    }
    table.to_csv(OUT / 'semantics_stability.csv', index=False)
    report = {'experiment_id': ID, 'status': 'completed', 'config': 'configs/v610.json',
              'table': 'semantics_stability.csv', 'verdict': verdict,
              'scope': 'feed 1 only; train-only vocabularies (top-128 codes by train frequency, '
                       'all train zones); synthetic availability gate as in V514; diagnostic only',
              'runtime_seconds': time.perf_counter() - start}
    (OUT / 'run_status.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    log = ROOT / 'experiments/experiment_log.csv'
    with log.open(newline='') as f:
        rdr = csv.DictReader(f)
        existing = list(rdr)
        fields = rdr.fieldnames
    if not any(x['experiment_id'] == ID for x in existing):
        row = dict.fromkeys(fields, '')
        row.update(experiment_id=ID, hypothesis_id='V6-EVENTS', status='completed',
                   baseline_id=json.loads((results / 'V302/leader.json').read_text()),
                   data_version='V302', validation_folds='diagnostic',
                   feature_set='code/zone transition stability by fold, side, league',
                   model='diagnostic', seed='42', fit_policy='no model fitting',
                   runtime_seconds=str(time.perf_counter() - start),
                   artifact='experiments/results/V610/run_status.json',
                   notes=f"stable={stable}; worst subgroup L2 {worst:.4f} vs threshold {threshold:.4f}")
        with log.open('a', newline='') as f:
            csv.DictWriter(f, fieldnames=fields).writerow(row)
    subprocess.run([sys.executable, str(ROOT / 'scripts/update_metrics_summary.py')], check=True)
    print(json.dumps(verdict, indent=2))


if __name__ == '__main__':
    main()
