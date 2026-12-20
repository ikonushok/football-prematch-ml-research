"""Spring 2026 release pipeline: frozen V605.fixed_blend leader.

Composition: 0.8 * V517.blend10 + 0.1 * V408R1.activity + 0.1 * V409R1.without_league.
Mirrors the validated December one-shot procedure (scripts/run_v604.py,
experiments/results/V604/run_status.json): base components are refit only on
matches with availability strictly before the cutoff; all meta-weights
(corrections, V417S1 joint stack, branch stacks, fixed blend coefficients) are
frozen artifacts fitted on pre-December inner periods and loaded from hashed
caches under experiments/results. No network access, no spring labels used.

Staged API (used by the final notebook, one stage per cell):
    ctx = prepare(root, cutoff, end)      # canonical table
    stage_base(ctx)                       # base features, blocks, ratings, events
    stage_components(ctx)                 # R11C family components
    stage_history(ctx)                    # graph/summary/state history tables
    stage_corrections(ctx)                # V309/V317/V321/V322 corrections
    stage_stack(ctx)                      # V417S1 joint stack
    stage_empirical_bayes(ctx)            # V509 EB
    stage_dynamics(ctx)                   # V508 GAS + V517 GRU
    stage_branches(ctx)                   # V408R1/V409R1 branches + blend
    predictions, ids = assemble(ctx)
solve_v6(root, ...) remains as the one-call wrapper (used by scripts/run_v612.py).
"""
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.alternative_ratings import ratings
from src.availability import attach_fixed_result_availability
from src.canonical_matches import build_canonical_matches
from src.combined_blocks import blocks, design
from src.corner_strength import corner_residual_features
from src.count_metrics import TARGETS
from src.final_history import build_base
from src.final_solution import OUTPUT, event_matrix, frequencies, predict, read_config, validate_output
from src.gas_count import prepare as gas_prepare, predict_prepared, fit_prepared
from src.goal_quality import goal_blocks
from src.hierarchical_penalties import estimate_block_ridges
from src.match_sequences import build_match_sequences
from src.sequence_count import fit_sequence, predict_sequence
from src.structural_poisson import StructuralPoisson, predict_structural_counts
from src.target_ensemble import weights as _ens_weights
from src.v3_blend import joint, correction
from src.v3_strength import graph_history, states, summaries

FAMILIES = ["hist", "poisson_glm", "median"]
RES = Path(__file__).resolve().parents[1] / "experiments" / "results"
FROZEN_CACHES = {
    "V303_full_F3": RES / "V303/full/F3.parquet",
    "V403_outer_F3": RES / "V403/outer_F3.parquet",
    "V408R1_activity_F3": RES / "V408R1/components/activity/F3.parquet",
    "V409R1_without_league_F3": RES / "V409R1/components/without_league/F3.parquet",
}


def _stack_arrays(a, b, y):
    return np.column_stack([b[:, j] @ _ens_weights(y[:, j], a[:, j]) for j in range(4)])


def _observations(d):
    return np.stack([d[[TARGETS[i], TARGETS[i + 2],
                        *[k + "_" + side for k in ["xg", "shots", "sot", "bigc"]]]].to_numpy(float)
                     for i, side in enumerate("ha")], axis=1)


def _log(ctx, msg):
    print(f"[{time.perf_counter() - ctx['tick']:7.1f}s] {msg}", flush=True)


def prepare(root, cutoff="2026-03-01", end="2026-06-01"):
    """Stage 1: canonical table, evaluation ids, availability gate."""
    ctx = {"tick": time.perf_counter(), "root": Path(root),
           "CUTOFF": pd.Timestamp(cutoff), "END": pd.Timestamp(end)}
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    for name, path in FROZEN_CACHES.items():
        if not path.exists():
            raise FileNotFoundError(f"Frozen meta-fit cache missing: {name} -> {path}")
    root = ctx["root"]
    CUTOFF, END = ctx["CUTOFF"], ctx["END"]
    _log(ctx, "[1/9] каноническая таблица матчей: чтение parquet")
    folders = [root / "data"]
    spring_dir = root / "data/spring"
    if (spring_dir / "core_matches.parquet").exists():
        folders.append(spring_dir)
    def read(name):
        frames = []
        for folder in folders:
            path = folder / f"{name}.parquet"
            if not path.exists():
                raise FileNotFoundError(f"Required employer input: {path}")
            filt = [("kickoff_utc", "<", END)]
            if folder != root / "data":
                filt.append(("kickoff_utc", ">=", CUTOFF))
            frames.append(pd.read_parquet(path, filters=filt))
        return pd.concat(frames, ignore_index=True)
    core = read("core_matches")
    _log(ctx, "  core_matches прочитаны")
    dec = pd.Index(core.loc[core.kickoff_utc >= CUTOFF, "match_id"], name="match_id")
    if dec.empty:
        raise ValueError("No spring evaluation matches")
    _log(ctx, "  open_matches прочитаны, сборка канонической таблицы")
    d = attach_fixed_result_availability(build_canonical_matches(read("open_matches"), core),
                                         delay_hours=3).reset_index(drop=True)
    _log(ctx, f"  таблица собрана: {len(d):,} матчей")
    if not d.match_id.is_unique:
        raise ValueError("Duplicate match_id")
    h = d.set_index("match_id")
    train_mask = (d.availability_time < CUTOFF).to_numpy()
    if set(d.match_id[train_mask]) & set(dec):
        raise ValueError("Train/test overlap")
    ctx.update(folders=folders, d=d, h=h, dec=dec, train_mask=train_mask)
    return ctx


def stage_base(ctx):
    """Stage 2: base features, blocks, ratings, feed-1 event frequencies."""
    d, h, dec, train_mask = ctx["d"], ctx["h"], ctx["dec"], ctx["train_mask"]
    root, folders = ctx["root"], ctx["folders"]
    _log(ctx, "[2/9] базовые признаки: история команд")
    base = build_base(d)
    _log(ctx, "  блоки и рейтинги")
    groups = blocks(d, base, read_config(root, "e016"), read_config(root, "e015")["variants"]["step08_half180"])
    full = design(groups, "BPSDC").join(list(ratings(d)[0].values()))
    _log(ctx, "  блоки качества голов")
    q, a = goal_blocks(d, groups["S"])
    feed_paths = [f / "feed1_events.parquet" for f in folders]
    _log(ctx, "  матрица событий feed1 (большая лента, читается частями)")
    matrix = event_matrix([p for p in feed_paths if p.exists()], d)
    events = frequencies(matrix, d, train_mask)
    _log(ctx, "  частоты кодов событий готовы")
    coverage = groups["P"].loc[dec].fillna(0).min(axis=1) > 0
    spring_feed_missing = len(folders) > 1 and not (folders[-1] / "feed1_events.parquet").exists()
    if spring_feed_missing:
        events.loc[dec, :] = np.nan
    ctx.update(base=base, full=full, q=q, a=a, events=events, coverage=coverage)


def stage_components(ctx):
    """Stage 3: R11C family components (hist / poisson_glm / catboost / median)."""
    root, h, dec = ctx["root"], ctx["h"], ctx["dec"]
    CUTOFF = ctx["CUTOFF"]
    _log(ctx, "[3/9] компоненты R11C: 4 семейства × 4 цели")
    x = ctx["full"].join(ctx["events"])
    g = x.join(ctx["q"]).join(ctx["a"])
    cfg = read_config(root, "final")
    for w in cfg["weights"].values():
        w.clear()
        w.update({k: .25 for k in ("hist", "poisson_glm", "catboost", "median")})
    fitted = predict(root, h, CUTOFF, pd.Series(dec, name="match_id"), x, g, cfg, components=True)
    comp4 = pd.concat([p.add_prefix(n + "__") for n, p in fitted.items()], axis=1)
    comp4["coverage"] = ctx["coverage"]
    ctx["comp4"] = comp4
    _log(ctx, "  компоненты готовы")


def stage_history(ctx):
    """Stage 4: graph/summary/state history tables for corrections."""
    d, base = ctx["d"], ctx["base"]
    _log(ctx, "[4/9] таблицы историй (графы сил)")
    obs = _observations(d)
    hist = {}
    for decay in [None, 90, 180]:
        names = [f"m{decay}_{k}" for k in ["g", "c", "xg", "shots", "sot"]]
        hist[decay] = graph_history(d, obs[:, 0, :5] - obs[:, 1, :5], names, decay)
        _log(ctx, f"  граф decay={decay}")
    summary = summaries(d, obs)
    _log(ctx, "  сводки готовы")
    state = states(d, obs)
    _log(ctx, "  состояния готовы")
    corner_residual_features(d, base)
    ctx.update(hist=hist, summary=summary, state=state)


def stage_corrections(ctx):
    """Stage 5: V309/V317/V321/V322 correction models."""
    h, dec, CUTOFF = ctx["h"], ctx["dec"], ctx["CUTOFF"]
    _log(ctx, "[5/9] корректирующие модели")
    prior = pd.read_parquet(FROZEN_CACHES["V303_full_F3"])
    ix = prior.index[(h.loc[prior.index, "availability_time"] < CUTOFF).to_numpy()]
    if not len(ix) or len(ix.intersection(dec)):
        raise ValueError("Invalid inner set")
    y = h.loc[ix, TARGETS].to_numpy(float)
    comp4 = ctx["comp4"]
    a3 = np.stack([prior.loc[ix, [f + "__" + t for t in TARGETS]].to_numpy(float) for f in FAMILIES], axis=2)
    b4 = np.stack([comp4.loc[dec, [f + "__" + t for t in TARGETS]].to_numpy(float) for f in FAMILIES], axis=2)
    p = _stack_arrays(a3, a3, y)
    qv = _stack_arrays(a3, b4, y)
    _log(ctx, "  базовый стек весов")
    mNone = ctx["hist"][None]
    summary, state = ctx["summary"], ctx["state"]
    idx = ix.append(dec)
    def s(regex):
        return summary.loc[idx].filter(regex="^(" + regex + ")_")
    def u(regex):
        return state.loc[idx].filter(regex="^(" + regex + ")_")
    z309 = qv.copy()
    for j in range(4):
        cut = np.median(a3[:, j].mean(1))
        train = a3[:, j].mean(1) > cut
        valid = b4[:, j].mean(1) > cut
        for k in (False, True):
            m = train == k
            if m.sum() > 100:
                z309[valid == k, j] = b4[valid == k, j] @ _ens_weights(y[m, j], a3[m, j])
    _log(ctx, "  V309 (интенсивность)")
    shrink = s("shrink")
    opp = s("opp")
    n = s("n")
    league = s("league")
    defense = (opp.to_numpy() * n.to_numpy() + 10 * league.to_numpy()) / (n.to_numpy() + 10)
    opp_block = pd.concat([shrink, pd.DataFrame(defense, index=idx),
                           mNone.loc[idx].filter(regex="^mNone_(g|c)_")], axis=1)
    atk = u("activity").filter(like="attack")
    dfns = u("activity").filter(like="allow")
    joint_block = pd.concat([atk, dfns], axis=1)
    tempo_block = s("tempo|league")
    models = {}
    for name, block in (("V317", opp_block), ("V321", joint_block), ("V322", tempo_block)):
        xa = block.loc[ix].to_numpy(float)
        xb = block.loc[dec].to_numpy(float)
        keep = np.isfinite(xa).any(0)
        models[name] = correction(y, p, qv, xa[:, keep], xb[:, keep]) if keep.any() else qv.copy()
        _log(ctx, f"  {name} готова")
    models["V309"] = z309
    ctx.update(corr_models=models, corr_p=p, corr_qv=qv)


def stage_stack(ctx):
    """Stage 6: V417S1 joint stack of the four corrections."""
    h = ctx["h"]
    _log(ctx, "[6/9] стек V417S1")
    outer3 = pd.read_parquet(FROZEN_CACHES["V403_outer_F3"])
    x3 = np.stack([outer3[[m + "__" + t for t in TARGETS]].to_numpy(float)
                   for m in ("V309", "V317", "V321", "V322")], axis=2)
    y3 = h.loc[outer3.index, TARGETS].to_numpy(float)
    models = ctx["corr_models"]
    z4 = np.stack([models[m] for m in ("V309", "V317", "V321", "V322")], axis=2)
    v417, w417 = joint(y3, x3, z4, finite_difference_step=1e-5)
    ctx["v417"] = v417
    _log(ctx, "  стек готов")


def stage_empirical_bayes(ctx):
    """Stage 7: V509 empirical Bayes blend."""
    d, dec, CUTOFF, END = ctx["d"], ctx["dec"], ctx["CUTOFF"], ctx["END"]
    _log(ctx, "[7/9] эмпирический Байес V509")
    train_df = d.loc[d.availability_time < CUTOFF].copy()
    test_df = d.loc[d.is_core_match & (d.kickoff_utc >= CUTOFF) & (d.kickoff_utc < END)].copy()
    fams = {}
    for family in ("goals", "corners"):
        penalties, _ = estimate_block_ridges(train_df, family)
        fams[family] = StructuralPoisson(ridge=20, max_iter=400, block_ridges=penalties).fit(train_df, family=family)
        _log(ctx, f"  EB {family}: модель обучена")
    eb = predict_structural_counts([fams["goals"], fams["corners"]], test_df).loc[dec, TARGETS].to_numpy(float)
    ctx["v509"] = .9 * ctx["v417"] + .1 * eb
    _log(ctx, "  V509 готов")


def stage_dynamics(ctx):
    """Stage 8: V508 GAS dynamics, V508W blend, V517 GRU sequence model."""
    d, h, dec, base, CUTOFF = ctx["d"], ctx["h"], ctx["dec"], ctx["base"], ctx["CUTOFF"]
    _log(ctx, "[8/9] динамика V508 (GAS) и рекуррентная модель V517 (GRU)")
    current = d.copy()
    priors = base
    evalmask = (current.is_core_match & (current.kickoff_utc >= CUTOFF)).to_numpy()
    opt = np.zeros((len(dec), 4))
    for start_idx, family in ((0, "goals"), (2, "corners")):
        prepared = gas_prepare(current, priors, family)
        historical = current.loc[current.kickoff_utc < CUTOFF].copy().reset_index(drop=True)
        hp = gas_prepare(historical, priors.loc[historical.match_id], family)
        hm = ((historical.availability_time < CUTOFF)
              & (historical.kickoff_utc >= CUTOFF - pd.Timedelta(days=730))).to_numpy()
        fitted_params, _ = fit_prepared(hp, hm, season_reset=1.0)
        opt[:, start_idx:start_idx + 2] = predict_prepared(prepared, fitted_params, 1.)[evalmask]
        _log(ctx, f"  GAS {family}: модель обучена")
    v508w = .99 * ctx["v509"] + .01 * opt
    _log(ctx, "  последовательности матчей для GRU")
    sequences = build_match_sequences(current, length=10)
    train_np = (current.availability_time < CUTOFF).to_numpy()
    train_ids = pd.Index(current.match_id[train_np])
    imp = SimpleImputer(strategy="median")
    scale = StandardScaler()
    X = scale.fit_transform(imp.fit_transform(priors.loc[train_ids]))
    V = scale.transform(imp.transform(priors.loc[dec]))
    yg = h.loc[train_ids, TARGETS].to_numpy(float)
    _log(ctx, "  GRU: обучение (5 эпох)")
    gru_model, loss = fit_sequence(X, sequences[train_np], yg, use_sequence=True, epochs=5, seed=42)
    _log(ctx, f"  GRU: обучен, loss={float(loss[-1]) if isinstance(loss, (list, tuple)) else float(loss):.4f}")
    gru = predict_sequence(gru_model, V, sequences[evalmask], use_sequence=True)
    ctx["v517"] = .9 * v508w + .1 * gru
    _log(ctx, "  V517.blend10 готов")


def stage_branches(ctx):
    """Stage 9: V408R1/V409R1 branch retrains and the fixed leader blend."""
    root, h, dec, CUTOFF = ctx["root"], ctx["h"], ctx["dec"], ctx["CUTOFF"]
    _log(ctx, "[9/9] ветки V408R1/V409R1 и финальный бленд")
    cfg3 = read_config(root, "final")
    for w in cfg3["weights"].values():
        w.clear()
        w.update({"hist": 1 / 3, "poisson_glm": 1 / 3, "median": 1 / 3})
    summary, state = ctx["summary"], ctx["state"]
    activity_block = state.filter(regex="^activity_").add_prefix("v4_")
    opponent_block = pd.concat([summary.filter(regex="^(shrink|opp|league)_").add_prefix("v4_"),
                                state.filter(regex="^activity_").add_prefix("v4s_")], axis=1)
    without_league = opponent_block.drop(columns=opponent_block.filter(regex="^v4_league_").columns)
    branch_pred = {}
    for bname, (cache_key, extra) in {"activity": ("V408R1_activity_F3", activity_block),
                                      "without_league": ("V409R1_without_league_F3", without_league)}.items():
        common = ctx["full"].join(ctx["events"]).join(extra)
        goals = common.join(ctx["q"]).join(ctx["a"])
        bfitted = predict(root, h, CUTOFF, pd.Series(dec, name="match_id"), common, goals, cfg3, components=True)
        prev = pd.read_parquet(FROZEN_CACHES[cache_key])
        inner = prev.index[(h.loc[prev.index, "availability_time"] < CUTOFF).to_numpy()]
        yb = h.loc[inner, TARGETS].to_numpy(float)
        train3 = np.stack([prev.loc[inner, [f + "__" + t for t in TARGETS]].to_numpy(float) for f in FAMILIES], axis=2)
        outer4 = np.stack([bfitted[f].loc[dec, TARGETS].to_numpy(float) for f in FAMILIES], axis=2)
        branch_pred[bname] = _stack_arrays(train3, outer4, yb)
        _log(ctx, f"  ветка {bname} готова")
    ctx["leader"] = .8 * ctx["v517"] + .1 * branch_pred["activity"] + .1 * branch_pred["without_league"]
    _log(ctx, "  бленд лидера собран")


def assemble(ctx):
    """Contract-checked output frame in OUTPUT schema plus expected ids."""
    dec = ctx["dec"]
    out = dec.to_frame()
    for j, t in enumerate(TARGETS):
        out[t.removesuffix("_90")] = np.maximum(ctx["leader"][:, j], 0.0)
    ids = pd.Series(dec, name="match_id")
    validate_output(out, ids)
    _log(ctx, f"конвейер V605.fixed_blend завершён за {time.perf_counter() - ctx['tick']:.1f} с")
    return out, ids


STAGES = [stage_base, stage_components, stage_history, stage_corrections,
          stage_stack, stage_empirical_bayes, stage_dynamics, stage_branches]


def solve_v6(root, cutoff="2026-03-01", end="2026-06-01", workdir=None):
    """One-call wrapper: all stages in order. Returns (predictions, expected ids)."""
    ctx = prepare(root, cutoff, end)
    for stage in STAGES:
        stage(ctx)
    return assemble(ctx)
