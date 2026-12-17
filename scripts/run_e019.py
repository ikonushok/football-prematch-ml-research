"""Inventory three event feeds and evaluate fold-local neutral vocabularies."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = str(min(16, os.cpu_count() or 1))
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy import sparse
from src.availability import attach_fixed_result_availability
from src.canonical_matches import build_canonical_matches
from src.count_metrics import TARGETS, count_metrics
from src.event_inventory import (MAX_CODES, associations, code_totals, conditional_mi, lagged_profiles,
                                 scan_events, summary_key, support)
from src.poisson_gbdt import default_gbdt_feature_columns, fit_poisson_gbdt_models, predict_poisson_gbdt_models
from src.research_diagnostics import paired_macro_bootstrap
from src.team_elo import build_team_elo
from src.team_ewma import build_team_ewma
from src.temporal_features import build_point_in_time_features

CONFIG = json.loads((ROOT / "configs/e019.json").read_text())
MODEL = json.loads((ROOT / CONFIG["model_config"]).read_text())["model"]
FOLDS = json.loads((ROOT / CONFIG["folds_config"]).read_text())["folds"]


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def register(result):
    path = ROOT / "experiments/experiment_log.csv"
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    if any(r["experiment_id"] == "E019" for r in rows):
        raise ValueError("E019 already registered")
    best = result["best"]
    row = dict.fromkeys(fields, "")
    row.update(experiment_id="E019", hypothesis_id="H06_H07_H17", status="completed" if any(result["screened"].values()) else "rejected",
               baseline_id="E013.elo_margin", data_version="EDA SHA256 verified E011; event cache hashes E019",
               train_cutoff="fold-local availability", validation_folds="F1-F3",
               feature_set=f"E013 + neutral event profiles; best={best}", model="poisson_gbdt",
               hyperparameters="top20/50, support500, MI20, side20; delay=3h; seed=42", seed="42",
               fit_policy="fold-local vocabulary and frozen GBDT; availability-gated histories",
               runtime_seconds=str(result["runtime_seconds"]), artifact="experiments/results/E019/run_status.json",
               notes="Scenario only; publication time unverified. No semantic code mapping established.")
    mapping = {"mae_home_goals": "MAE_home_goals_90", "mae_away_goals": "MAE_away_goals_90",
               "mae_home_corners": "MAE_home_corners_90", "mae_away_corners": "MAE_away_corners_90",
               "poisson_dev_home_goals": "deviance_home_goals_90", "poisson_dev_away_goals": "deviance_away_goals_90",
               "poisson_dev_home_corners": "deviance_home_corners_90", "poisson_dev_away_corners": "deviance_away_corners_90",
               "mae_total_goals": "MAE_total_goals", "mae_total_corners": "MAE_total_corners"}
    for col, metric in mapping.items():
        row[col] = str(sum(v[best][metric]["value"] for v in result["metrics"].values()) / len(FOLDS))
    rows.append(row)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    subprocess.run([sys.executable, "scripts/update_metrics_summary.py"], check=True)


def inventory(matrix, train, matches):
    order = train[np.argsort(matches.kickoff_utc.to_numpy()[train], kind="stable")]
    split = int(len(order)*.7)
    early, late = order[:split], order[split:]
    freq = support(matrix, train)
    ranked = np.lexsort((np.arange(MAX_CODES), -freq))
    ranked = ranked[freq[ranked] > 0]
    if not len(ranked):
        return ({v: [] for v in CONFIG["variants"]},
                {"codes": [], "match_support": [], "status": "No training coverage; E013 fallback"})
    mi = conditional_mi(matrix, early, matches)
    eligible = ranked[freq[ranked] >= 500]
    mi_rank = sorted(eligible, key=lambda c: (-mi[c], -freq[c], c))[:20]
    vocab = {"top20": ranked[:20].tolist(), "top50": ranked[:50].tolist(),
             "support500": eligible.tolist(), "mi20": list(map(int, mi_rank)),
             "side20": ranked[:20].tolist()}
    codes = ranked.tolist()
    assoc_early, assoc_late = associations(matrix, early, matches, codes), associations(matrix, late, matches, codes)
    binary = code_totals(matrix[train])[:, ranked[:20]].astype(bool).astype(np.int64)
    co = (binary.T @ binary).toarray()
    side_counts = {}
    for side, offset in (("home", 0), ("away", 1), ("unknown", 2)):
        side_counts[side] = np.asarray(matrix[train][:, ranked*3+offset].sum(axis=0)).ravel().tolist()
    # Prevalence stability by season and league, restricted to this fold's train.
    b = code_totals(matrix[train])[:, ranked].astype(bool).astype(np.int64)
    d = matches.iloc[train].reset_index(drop=True)
    stability = {}
    for field in ("league_id", "season_id"):
        groups = d.groupby(field, dropna=False, sort=False).indices
        stability[field] = [{"group": str(key), "n": len(ix),
                             "code_matches": np.asarray(b[ix].sum(axis=0)).ravel().tolist()}
                            for key, ix in groups.items() if len(ix) >= 100]
    return vocab, {"codes": codes, "match_support": freq[ranked].tolist(),
                   "side_event_counts": side_counts, "conditional_mi_early": mi[ranked].tolist(),
                   "early_associations": assoc_early, "late_associations": assoc_late,
                   "top20_cooccurrence_matches": co.tolist(), "stability": stability,
                   "semantics": "Unconfirmed. Correlations are candidates only; no code mapped to a football action."}


def main():
    out = ROOT / "experiments/results/E019"
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    if (out / "run_status.json").exists():
        raise FileExistsError("E019 already completed")
    started = time.perf_counter()
    print("E019 loading development", flush=True)
    filters = [("kickoff_utc", "<", pd.Timestamp("2025-12-01"))]
    core = pd.read_parquet("data/core_matches.parquet", filters=filters)
    opened = pd.read_parquet("data/open_matches.parquet", filters=filters)
    available = attach_fixed_result_availability(build_canonical_matches(opened, core), delay_hours=3).reset_index(drop=True)
    del opened
    manifests = {}
    for feed in CONFIG["feeds"]:
        path = ROOT / f"data/feed{feed}_events.parquet"
        key = summary_key(path, available)
        dest, manifest = cache / f"feed{feed}.npz", cache / f"feed{feed}.json"
        if dest.exists() and manifest.exists():
            entry = json.loads(manifest.read_text())
            if entry["key"] != key:
                raise ValueError(f"Stale E019 cache for feed{feed}")
        else:
            print("E019 scanning feed", feed, flush=True)
            matrix, audit = scan_events(path, available)
            sparse.save_npz(dest, matrix)
            entry = {"key": key, "audit": audit}
            save(manifest, entry)
            del matrix
        manifests[str(feed)] = entry
        print("E019 feed", feed, "cache ready", entry["audit"], flush=True)
    print("E019 building E013 features", flush=True)
    base = build_point_in_time_features(available).set_index("match_id")
    ewma = build_team_ewma(available, base, half_lives=(90,))[90]
    elo = build_team_elo(available)["elo_margin"]
    base = base.loc[:, default_gbdt_feature_columns()].join(ewma).join(elo)
    history = available.set_index("match_id")
    frames, metrics, books = {f["id"]: {} for f in FOLDS}, {f["id"]: {} for f in FOLDS}, {}
    for feed in CONFIG["feeds"]:
        matrix = sparse.load_npz(cache / f"feed{feed}.npz")
        books[str(feed)] = {}
        for fold in FOLDS:
            fid = fold["id"]
            start, end = pd.Timestamp(fold["start"]), pd.Timestamp(fold["end"])
            train_rows = np.flatnonzero(((available.kickoff_utc < start) & (available.availability_time < start)).to_numpy())
            ids = pd.Index(available.match_id.iloc[train_rows])
            truth = core.loc[(core.kickoff_utc >= start) & (core.kickoff_utc < end)].set_index("match_id").loc[:, list(TARGETS)]
            assert not ids.intersection(truth.index).size
            saved_frame = out / f"feed{feed}_{fid}.parquet"
            saved_book = out / f"feed{feed}_{fid}_codebook.json"
            if saved_frame.exists() and saved_book.exists():
                frame = pd.read_parquet(saved_frame)
                book = json.loads(saved_book.read_text())
                if not frame.loc[truth.index, list(TARGETS)].equals(truth):
                    raise ValueError("Saved fold truth mismatch")
                codes = book["codes"]
                freq = dict(zip(codes, book["match_support"]))
                mi = dict(zip(codes, book["conditional_mi_early"]))
                eligible = [c for c in codes if freq[c] >= 500]
                vocab = {"top20": codes[:20], "top50": codes[:50], "support500": eligible,
                         "mi20": sorted(eligible, key=lambda c: (-mi[c], -freq[c], c))[:20],
                         "side20": codes[:20]}
                books[str(feed)][fid] = vocab
                metrics[fid]["control"] = count_metrics(truth, frame[[f"control__{t}" for t in TARGETS]].rename(
                    columns={f"control__{t}": t for t in TARGETS}))
                for variant in CONFIG["variants"]:
                    name = f"feed{feed}_{variant}"
                    metrics[fid][name] = count_metrics(truth, frame[[f"{name}__{t}" for t in TARGETS]].rename(
                        columns={f"{name}__{t}": t for t in TARGETS}))
                frames[fid][feed] = frame
                print("E019 reuse", feed, fid, flush=True)
                continue
            print("E019 inventory", feed, fid, flush=True)
            vocab, book = inventory(matrix, train_rows, available)
            books[str(feed)][fid] = vocab
            save(out / f"feed{feed}_{fid}_codebook.json", book)
            old = pd.read_parquet(ROOT / f"experiments/results/E013/{fid}.parquet")
            control = old.loc[truth.index, [f"elo_margin__{t}" for t in TARGETS]].rename(
                columns={f"elo_margin__{t}": t for t in TARGETS})
            if not old.loc[truth.index, list(TARGETS)].equals(truth):
                raise ValueError("Control truth mismatch")
            frame = truth.join(history.loc[truth.index, ["kickoff_utc", "league_id", "season_id"]])
            for t in TARGETS:
                frame[f"control__{t}"] = control[t]
            metrics[fid]["control"] = count_metrics(truth, control)
            union = sorted(set(c for codes in vocab.values() for c in codes))
            print("E019 profiles", feed, fid, len(union), flush=True)
            profiles = lagged_profiles(available, matrix, union) if union else None
            side_profiles = lagged_profiles(available, matrix, vocab["side20"], side_aware=True) if union else None
            for variant in CONFIG["variants"]:
                name = f"feed{feed}_{variant}"
                if not vocab[variant]:
                    metrics[fid][name] = count_metrics(truth, control)
                    for t in TARGETS:
                        frame[f"{name}__{t}"] = control[t]
                    continue
                if variant == "side20":
                    extra = side_profiles
                else:
                    cols = [f"{s}_event{c}" for s in ("home", "away") for c in vocab[variant]]
                    extra = profiles.loc[:, cols]
                features = base.join(extra)
                print("E019 fit", fid, name, "features", len(features.columns), flush=True)
                models, fitted = fit_poisson_gbdt_models(features.loc[ids].reset_index(),
                    history.loc[ids, list(TARGETS)], feature_columns=list(features.columns), **MODEL)
                pred = predict_poisson_gbdt_models(models, features.loc[truth.index].reset_index(),
                                                  feature_columns=fitted).loc[truth.index]
                metrics[fid][name] = count_metrics(truth, pred)
                for t in TARGETS:
                    frame[f"{name}__{t}"] = pred[t]
                del features, models, pred
            frame.to_parquet(out / f"feed{feed}_{fid}.parquet")
            frames[fid][feed] = frame
            del profiles, side_profiles, frame
        del matrix
    merged = []
    for fold in FOLDS:
        parts = frames[fold["id"]]
        frame = parts[1].copy()
        for feed in (2,3):
            cols = [c for c in parts[feed] if c.startswith(f"feed{feed}_")]
            frame = frame.join(parts[feed][cols])
        merged.append(frame)
    names = [f"feed{f}_{v}" for f in CONFIG["feeds"] for v in CONFIG["variants"]]
    bootstrap = {name: [paired_macro_bootstrap(merged, base="control", candidate=name, block_days=d)
                         for d in (7,14,28)] for name in names}
    guards = {name: [{"fold": fid, "metric": k, "ratio": v["value"]/m["control"][k]["value"]}
                     for fid,m in metrics.items() for k,v in m[name].items()
                     if v["value"]/m["control"][k]["value"] > 1.05] for name in names}
    screened = {n: bool(not guards[n] and b[0]["score"] <= .9975 and
                         sum(s < 1 for s in b[0]["fold_scores"]) >= 2 and b[0]["ci95"][1] < 1)
                for n,b in bootstrap.items()}
    best = min(names, key=lambda n: bootstrap[n][0]["score"])
    result = {"experiment_id": "E019", "status": "completed", "best": best, "screened": screened,
              "bootstrap": bootstrap, "guardrails": guards, "metrics": metrics, "vocabularies": books,
              "cache_manifests": manifests, "runtime_seconds": round(time.perf_counter()-started, 3),
              "spring_evaluated": False, "december_evaluated": False}
    save(out / "run_status.json", result)
    subprocess.run([sys.executable, "scripts/summarize_e019.py"], check=True)
    register(result)
    print("E019 completed", best, screened, flush=True)


if __name__ == "__main__":
    main()
