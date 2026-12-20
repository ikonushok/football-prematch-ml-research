"""Rebuild V321 on F1-F3 from raw employer inputs without touching v3 artifacts."""
import hashlib
import json
import re
import time
from pathlib import Path

# Import the historical runner first: it freezes BLAS thread counts before
# NumPy is loaded, which is required for byte-stable model reconstruction.
from run_r11c import (
    TARGETS,
    attach_fixed_result_availability,
    blocks,
    build_base,
    build_canonical_matches,
    design,
    frequencies,
    goal_blocks,
    inner_ids,
    predict,
    ratings,
    read_config,
    root,
)

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse

from run_v301 import digest
from src.v3_blend import correction
from src.v3_strength import states
from v3_history import observations
from v3_oof import stack_arrays


OUT = root / "experiments/results/V401"
STARTS = pd.date_range("2024-12-01", periods=4, freq="3MS")
T = list(TARGETS)
FAMILIES = ["hist", "poisson_glm", "median"]


def manifest(files):
    return {str(path.relative_to(root)): digest(path) for path in files}


def v321_event_matrix(path, d):
    """Rebuild the side-separated V302/V321 event representation from raw data."""
    ids = pd.Index(d.match_id)
    release = d.availability_time.to_numpy("datetime64[ns]")
    matrix = sparse.csr_matrix((len(d), 3072), dtype=np.int32)
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=650000, columns=["match_id", "event_time", "event", "side"]
    ):
        rows = ids.get_indexer(batch.column(0).to_numpy(zero_copy_only=False))
        stamp = batch.column(1).to_numpy(zero_copy_only=False)
        valid = rows >= 0
        gate = valid & (stamp < release[rows])

        def decode(column, transform):
            encoded = batch.column(column).dictionary_encode()
            dictionary = [transform(value) for value in encoded.dictionary.to_pylist()]
            dictionary.append(transform(""))
            indices = encoded.indices.fill_null(len(encoded.dictionary)).to_numpy(
                zero_copy_only=False
            )
            return np.asarray(dictionary)[indices]

        codes = decode(
            2, lambda value: int(value[5:]) if re.fullmatch(r"event[0-9]+", value) else -1
        )
        sides = decode(3, lambda value: {"home": 0, "away": 1}.get(value, 2))
        keep = gate & (codes >= 0) & (codes < 1024)
        matrix += sparse.csr_matrix(
            (np.ones(keep.sum(), np.int32), (rows[keep], 3 * codes[keep] + sides[keep])),
            shape=matrix.shape,
        )
    return matrix


def run(delay_hours=3, verify_reference=True, drop_feed=False):
    started = time.perf_counter()
    if OUT.exists():
        raise FileExistsError(f"Refuse to overwrite {OUT}")
    OUT.mkdir(parents=True)

    inputs = [
        root / "data/open_matches.parquet",
        root / "data/core_matches.parquet",
        root / "data/feed1_events.parquet",
        root / "experiments/results/V302/feed1.npz",
        root / "configs/e011_protocol.json",
        root / "configs/e015.json",
        root / "configs/e016.json",
        root / "configs/final.json",
        root / "scripts/run_v401.py",
        root / "src/v3_blend.py",
        root / "src/v3_strength.py",
    ]
    before = manifest(inputs)
    filters = [("kickoff_utc", "<", pd.Timestamp("2025-12-01"))]
    opened, core = [
        pd.read_parquet(root / f"data/{name}_matches.parquet", filters=filters)
        for name in ("open", "core")
    ]
    d = attach_fixed_result_availability(
        build_canonical_matches(opened, core), delay_hours=delay_hours
    ).reset_index(drop=True)
    if not d.match_id.is_unique:
        raise ValueError("Duplicate canonical match IDs")
    if not (d.availability_time == d.kickoff_utc + pd.Timedelta(hours=delay_hours)).all():
        raise ValueError("Unexpected result availability")

    h = d.set_index("match_id")
    base = build_base(d)
    if drop_feed and verify_reference:
        raise ValueError("Feed ablation cannot use full-model reference checks")
    matrix = None if drop_feed else v321_event_matrix(root / "data/feed1_events.parquet", d)
    if verify_reference:
        frozen_matrix = sparse.load_npz(root / "experiments/results/V302/feed1.npz")
        if (matrix != frozen_matrix).nnz:
            raise ValueError("Raw V321 event matrix does not match frozen V302 evidence")
    groups = blocks(
        d,
        base,
        read_config(root, "e016"),
        read_config(root, "e015")["variants"]["step08_half180"],
    )
    common_base = design(groups, "BPSDC").join(list(ratings(d)[0].values()))
    quality, adjusted = goal_blocks(d, groups["S"])
    state = states(d, observations(d))
    columns = [
        "activity_h_attack",
        "activity_a_attack",
        "activity_h_allow",
        "activity_a_allow",
    ]
    state = state[columns]
    cfg = read_config(root, "final")
    for target_weights in cfg["weights"].values():
        target_weights.update(
            {name: 0.25 for name in ("hist", "poisson_glm", "catboost", "median")}
        )

    previous = None
    folds = {}
    seen = set()
    for position, cutoff in enumerate(STARTS):
        end = cutoff + pd.DateOffset(months=3)
        ids = core.loc[
            (core.kickoff_utc >= cutoff) & (core.kickoff_utc < end), "match_id"
        ].reset_index(drop=True)
        train = d.availability_time < cutoff
        event_features = pd.DataFrame(index=h.index) if drop_feed else frequencies(matrix, d, train)
        common = common_base.join(event_features)
        components = predict(
            root,
            h,
            cutoff,
            ids,
            common,
            common.join(quality).join(adjusted),
            cfg,
            components=True,
        )
        component_delta = {}
        if verify_reference:
            frozen_components = pd.read_parquet(
                root / f"experiments/results/V303/full/F{position}.parquet"
            ).loc[ids]
            component_delta = {
                name: float(np.abs(components[name][T].to_numpy() -
                    frozen_components[[f"{name}__{target}" for target in T]].to_numpy()).max())
                for name in FAMILIES
            }
        print("component_delta", position, component_delta, flush=True)
        if position:
            fold = f"F{position}"
            inner = inner_ids(h, cutoff)
            inner_ids_flat = inner[0].append(inner[1:])
            if len(inner_ids_flat.intersection(ids)):
                raise ValueError(f"{fold}: training and evaluation overlap")
            released = h.loc[inner_ids_flat, "availability_time"] < cutoff
            if not released.all():
                raise ValueError(f"{fold}: unreleased inner labels")

            y = h.loc[inner_ids_flat, T].to_numpy(float)
            inner_components = np.stack(
                [previous[name].loc[inner_ids_flat, T].to_numpy(float) for name in FAMILIES],
                axis=2,
            )
            outer_components = np.stack(
                [components[name].loc[ids, T].to_numpy(float) for name in FAMILIES],
                axis=2,
            )
            inner_anchor = stack_arrays(inner_components, inner_components, y)
            outer_anchor = stack_arrays(inner_components, outer_components, y)
            if verify_reference:
                expected_r11c = pd.read_parquet(root / f"experiments/results/R11C/{fold}.parquet").loc[ids]
                np.testing.assert_allclose(outer_anchor, expected_r11c[[f"corrected__{target}" for target in T]], rtol=0, atol=1e-8)

            learned = {}
            prediction = correction(
                y,
                inner_anchor,
                outer_anchor,
                state.loc[inner_ids_flat].to_numpy(float),
                state.loc[ids].to_numpy(float),
                export=learned,
            )
            prediction_delta = None
            if verify_reference:
                expected = pd.read_parquet(root / f"experiments/results/V321/{fold}.parquet").loc[ids]
                expected_prediction = expected[[f"joint__{target}" for target in T]].to_numpy()
                prediction_delta = np.abs(prediction - expected_prediction)
            if not np.isfinite(prediction).all() or (prediction < 0).any():
                raise ValueError(f"{fold}: invalid prediction")
            if prediction_delta is not None and prediction_delta.max() > 1e-8:
                raise ValueError(f"{fold}: prediction mismatch {prediction_delta.max()}")
            if seen.intersection(ids):
                raise ValueError(f"{fold}: repeated evaluation IDs")
            seen.update(ids)

            frame = h.loc[ids, [*T, "kickoff_utc"]].copy()
            for index, target in enumerate(T):
                frame[f"replay__{target}"] = prediction[:, index]
            frame.to_parquet(OUT / f"{fold}.parquet")
            folds[fold] = {
                "cutoff": str(cutoff),
                "rows": len(ids),
                "inner_rows": len(inner_ids_flat),
                "max_inner_release": str(h.loc[inner_ids_flat, "availability_time"].max()),
                "prediction_delta": {
                    target: float(prediction_delta[:, index].max()) if prediction_delta is not None else None
                    for index, target in enumerate(T)
                },
                "state_columns": columns,
                "learned": learned,
                "ids_sha256": hashlib.sha256(
                    "\n".join(map(str, ids)).encode()
                ).hexdigest(),
            }
            print(fold, folds[fold]["prediction_delta"], flush=True)
        previous = components

    if len(seen) != 29090 or set(folds) != {"F1", "F2", "F3"}:
        raise ValueError("Incomplete V401 replay")
    after = manifest(inputs)
    if before != after:
        raise ValueError("Inputs changed during V401")
    report = {
        "experiment_id": "V401",
        "status": "completed",
        "baseline_id": "V321.joint",
        "seed": 42,
        "delay_hours": delay_hours,
        "tolerance": 1e-8,
        "rows": len(seen),
        "folds": folds,
        "inputs": before,
        "runtime_seconds": time.perf_counter() - started,
        "publication": "HOLD",
    }
    (OUT / "run_status.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run()
