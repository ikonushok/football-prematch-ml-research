"""Full fold-local retraining of the V408-V414 feature branches."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from run_r11c import (
    TARGETS, blocks, build_base, design, frequencies, goal_blocks, predict,
    ratings, read_config, root,
)
from run_v404_v407 import frame
from v3_oof import T, h, results, stack_arrays
from v3_registry import control, register


D = pd.read_parquet(results / "V302/matches.parquet")
H = D.set_index("match_id")
CORE = H.index[H.is_core_match]
STARTS = pd.date_range("2024-12-01", periods=4, freq="3MS")
BASE = build_base(D)
GROUPS = blocks(D, BASE, read_config(root, "e016"), read_config(root, "e015")["variants"]["step08_half180"])
COMMON_BASE = design(GROUPS, "BPSDC").join(list(ratings(D)[0].values()))
QUALITY, ADJUSTED = goal_blocks(D, GROUPS["S"])
from functools import lru_cache
from src.event_inventory import support, lagged_profiles

@lru_cache(None)
def events_matrix():
    return sparse.load_npz(results / "V302/feed1.npz")

STATE = pd.read_parquet(results / "V311/history/states.parquet")
SUMMARY = pd.read_parquet(results / "V311/history/summary.parquet")


def cols(frame_, regex, prefix):
    return frame_.filter(regex=regex).add_prefix(prefix)


ACTIVITY = cols(STATE, r"^activity_", "v4_")
OPPONENT = pd.concat([
    cols(SUMMARY, r"^(shrink|opp|league)_", "v4_"),
    cols(STATE, r"^activity_", "v4s_"),
], axis=1)
TEMPO = cols(SUMMARY, r"^tempo_", "v4_")
TEMPO_LEAGUE = cols(SUMMARY, r"^(tempo|league)_", "v4_")
tempo_values = TEMPO.to_numpy(float)
TEMPO_INTERACTION = TEMPO_LEAGUE.join(
    pd.DataFrame(
        tempo_values * (tempo_values - np.roll(tempo_values, tempo_values.shape[1] // 2, axis=1)),
        index=TEMPO.index,
        columns=[f"v4_interaction_{i}" for i in range(tempo_values.shape[1])],
    )
)
RELIABILITY = cols(SUMMARY, r"^(n|gap|eff)_", "v4_")
SHRINKAGE = cols(SUMMARY, r"^(n|gap|eff|shrink)_", "v4_")


STAGES = {
    "V408": {
        "activity": ACTIVITY,
    },
    "V409": {
        "smoothed": cols(SUMMARY, r"^shrink_", "v4_"),
        "opponent": OPPONENT,
        "without_league": OPPONENT.drop(columns=OPPONENT.filter(regex="^v4_league_").columns),
    },
    "V410": {
        "tempo": TEMPO,
        "tempoLeague": TEMPO_LEAGUE,
        "interaction": TEMPO_INTERACTION,
    },
    "V411": {
        "aux0": cols(STATE, r"^c_", "v4_"),
        "aux005": cols(STATE, r"^(c|c05)_", "v4_"),
        "aux015": cols(STATE, r"^(c|c15)_", "v4_"),
        "shots_control": cols(SUMMARY, r"^mean_[ha]_(shots|sot)$", "v4_"),
    },
    "V412": {
        "goals": cols(STATE, r"^g_", "v4_"),
        "with_xg": cols(STATE, r"^gx_", "v4_"),
        "with_xg_shots": cols(STATE, r"^gxs_", "v4_"),
    },
    "V413": {
        "withoutCoverage": pd.DataFrame(index=H.index),
        "reliability": RELIABILITY,
        "shrinkage": SHRINKAGE,
    },
    "V414": {
        "noFeed": None,
        "coverage": pd.DataFrame(index=H.index),
        "sideNeutral": pd.DataFrame(index=H.index),
    },
}


def ids_for(start):
    return CORE[(H.loc[CORE, "kickoff_utc"] >= start) & (H.loc[CORE, "kickoff_utc"] < start + pd.DateOffset(months=3))]


def event_features(start, mode):
    if mode == "noFeed":
        return pd.DataFrame(index=H.index)
    matrix = events_matrix()
    train = D.availability_time < start
    if mode == "sideNeutral":
        counts = support(matrix, np.flatnonzero(train))
        order = np.lexsort((np.arange(len(counts)), -counts))
        codes = order[counts[order] > 0][:20]
        if not len(codes):
            raise ValueError("No training codes")
        return event_features(start, "coverage").join(lagged_profiles(D, matrix, codes, side_aware=True))
    features = frequencies(matrix, D, train)
    if mode == "coverage":
        return features.filter(regex=r"feed1_coverage$")
    return features


def components(stage, variant, extra, position, start):
    cache = results / (stage + "R1") / "components" / variant / f"F{position}.parquet"
    if cache.exists():
        saved = pd.read_parquet(cache)
        return {
            name: saved[[f"{name}__{target}" for target in T]].set_axis(T, axis=1)
            for name in ("hist", "poisson_glm", "median")
        }
    ids = pd.Series(ids_for(start), name="match_id")
    events = event_features(start, variant if stage == "V414" else "full")
    common = COMMON_BASE.join(events)
    if stage == "V413" and variant == "withoutCoverage":
        common = common.drop(columns=common.filter(regex="feed1_coverage$").columns)
    elif extra is not None and len(extra.columns):
        common = common.join(extra)
    goals = common.join(QUALITY).join(ADJUSTED)
    cfg = read_config(root, "final")
    for target_weights in cfg["weights"].values():
        target_weights.clear()
        target_weights.update({"hist": 1 / 3, "poisson_glm": 1 / 3, "median": 1 / 3})
    fitted = predict(root, H, start, ids, common, goals, cfg, components=True)
    joined = pd.concat([fitted[name].add_prefix(name + "__") for name in fitted], axis=1)
    cache.parent.mkdir(parents=True, exist_ok=True)
    joined.to_parquet(cache)
    return fitted


def run(stage):
    tick = time.perf_counter()
    variants = STAGES[stage]
    if variants.get("shots_control") is not None and variants["shots_control"].shape[1] != 4:
        raise ValueError("Expected four shot history columns")
    if any(x is not None and not len(x.columns) for x in variants.values()) and stage not in ("V413", "V414"):
        raise ValueError("Empty feature block")
    stage += "R1"
    if (results / stage).exists():
        raise FileExistsError(stage)
    stored = {name: [] for name in variants}
    for name, extra in variants.items():
        for position, start in enumerate(STARTS):
            stored[name].append(components(stage[:-2], name, extra, position, start))

    frames = []
    selection = {}
    candidate_names = []
    for fold in (1, 2, 3):
        ids = ids_for(STARTS[fold])
        truth_ids = stored[next(iter(variants))][fold]["hist"].index
        if not truth_ids.equals(ids):
            raise ValueError(f"{stage} F{fold}: ID mismatch")
        predictions = {}
        selection[str(fold)] = {}
        for name in variants:
            previous, current = stored[name][fold - 1], stored[name][fold]
            inner_ids = previous["hist"].index[
                H.loc[previous["hist"].index, "availability_time"] < STARTS[fold]
            ]
            y = H.loc[inner_ids, T].to_numpy(float)
            train = np.stack([previous[family].loc[inner_ids, T] for family in ("hist", "poisson_glm", "median")], axis=2)
            outer = np.stack([current[family].loc[ids, T] for family in ("hist", "poisson_glm", "median")], axis=2)
            prediction_all = stack_arrays(train, outer, y)
            predictions[name] = prediction_all
            selection[str(fold)][name] = {"inner_rows": len(inner_ids)}
            if stage == "V408R1" and name == "activity":
                predictions["activity_hist"] = outer[:, :, 0]
                predictions["activity_glm"] = outer[:, :, 1]
                pair_train = train[:, :, :2]
                predictions["activity_both"] = stack_arrays(pair_train, outer[:, :, :2], y)
        if not candidate_names:
            candidate_names = list(predictions)
        frames.append(frame(fold, {name: pd.DataFrame(value, index=ids, columns=T) for name, value in predictions.items()}))

    for f in frames:
        for name in candidate_names:
            if np.array_equal(f.filter(like=name+"__").values, f.filter(like="leader__").values):
                raise ValueError(f"Duplicate leader: {name}")
    register(
        stage,
        f"Feature retraining only: {', '.join(variants)}",
        time.perf_counter() - tick,
        {"selection": selection, "missing_file_safe": None},
        frames,
        candidate_names,
        status="partial",
        baseline=control(),
    )


if __name__ == "__main__":
    requested = sys.argv[1:] or list(STAGES)
    for key in requested:
        run(key)
