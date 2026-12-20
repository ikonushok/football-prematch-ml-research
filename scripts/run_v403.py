"""Build common nested inner forecasts for the four closest V3 leaders."""
import hashlib
import json
import time

import numpy as np
import pandas as pd

from run_v402 import ROOT, add_diagnostic
from v3_features import T, anchor, component, correction, dataset, h, inner, raw, results, stack_arrays, starts, weights, families


OUT = results / "V403"
MODELS = {
    "V309": "V309.intensity",
    "V317": "V317.opponent",
    "V321": "V321.joint",
    "V322": "V322.tempoLeague",
}


def digest_frame(frame):
    values = pd.util.hash_pandas_object(frame, index=True).values.tobytes()
    return hashlib.sha256(values).hexdigest()


def reference(fold, tag, ids):
    experiment, variant = tag.split(".")
    frame = pd.read_parquet(results / experiment / f"F{fold}.parquet").loc[ids]
    return frame[[f"{variant}__{target}" for target in T]].set_axis(T, axis=1)


def conditional_intensity(train_components, valid_components, y):
    prediction = stack_arrays(train_components, valid_components, y)
    for target in range(4):
        threshold = np.median(train_components[:, target].mean(1))
        train_group = train_components[:, target].mean(1) > threshold
        valid_group = valid_components[:, target].mean(1) > threshold
        for group in (False, True):
            mask = train_group == group
            if mask.sum() > 100:
                prediction[valid_group == group, target] = (
                    valid_components[valid_group == group, target]
                    @ weights(y[mask, target], train_components[mask, target])
                )
    return prediction


def run():
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=False)
    audit = {}
    all_inner = []
    all_outer = []
    for fold in (1, 2, 3):
        prior_ids = inner(fold)
        outer_ids = component(fold).index
        split = starts[fold] - pd.DateOffset(months=1)
        past_mask = (h.loc[prior_ids, "availability_time"] < split).to_numpy()
        valid_mask = (h.loc[prior_ids, "kickoff_utc"] >= split).to_numpy()
        past_ids, valid_ids = prior_ids[past_mask], prior_ids[valid_mask]
        if not len(past_ids) or not len(valid_ids):
            raise ValueError(f"F{fold}: empty nested split")
        if len(past_ids.intersection(valid_ids)) or len(valid_ids.intersection(outer_ids)):
            raise ValueError(f"F{fold}: overlapping nested windows")
        if not (h.loc[past_ids, "availability_time"] < h.loc[valid_ids, "kickoff_utc"].min()).all():
            raise ValueError(f"F{fold}: inner labels not released before validation")

        components = raw(fold - 1, families)[component(fold - 1).index.get_indexer(prior_ids)]
        train_components = components[past_mask]
        valid_components = components[valid_mask]
        y = h.loc[prior_ids, T].to_numpy(float)
        train_y = y[past_mask]
        base_train = stack_arrays(train_components, train_components, train_y)
        base_valid = stack_arrays(train_components, valid_components, train_y)
        predictions = {"V309": conditional_intensity(train_components, valid_components, train_y)}

        for key in (317, 321, 322):
            blocks = dataset(key, fold, prior_ids, outer_ids, y)
            variant = {317: "opponent", 321: "joint", 322: "tempoLeague"}[key]
            features = blocks[variant].loc[prior_ids].to_numpy(float)
            keep = np.isfinite(features[past_mask]).any(0)
            predictions[f"V{key}"] = correction(
                train_y,
                base_train,
                base_valid,
                features[past_mask][:, keep],
                features[valid_mask][:, keep],
            )

        inner_frame = pd.DataFrame(index=valid_ids)
        outer_frame = pd.DataFrame(index=outer_ids)
        for model, tag in MODELS.items():
            inner_frame = inner_frame.join(
                pd.DataFrame(predictions[model], index=valid_ids, columns=T).add_prefix(model + "__")
            )
            outer_frame = outer_frame.join(reference(fold, tag, outer_ids).add_prefix(model + "__"))
        if inner_frame.isna().any().any() or outer_frame.isna().any().any():
            raise ValueError(f"F{fold}: missing shared forecasts")
        if not inner_frame.index.is_unique or not outer_frame.index.is_unique:
            raise ValueError(f"F{fold}: duplicate IDs")

        # Column permutation must disappear after canonical model/target ordering.
        canonical = [f"{model}__{target}" for model in MODELS for target in T]
        shuffled = inner_frame[canonical[::-1]][canonical]
        pd.testing.assert_frame_equal(inner_frame[canonical], shuffled, check_exact=True)
        inner_frame.to_parquet(OUT / f"inner_F{fold}.parquet")
        outer_frame.to_parquet(OUT / f"outer_F{fold}.parquet")
        all_inner.append(inner_frame)
        all_outer.append(outer_frame)
        audit[f"F{fold}"] = {
            "past_rows": len(past_ids),
            "inner_rows": len(valid_ids),
            "outer_rows": len(outer_ids),
            "split": str(split),
            "max_training_release": str(h.loc[past_ids, "availability_time"].max()),
            "min_inner_kickoff": str(h.loc[valid_ids, "kickoff_utc"].min()),
            "inner_ids_sha256": hashlib.sha256("\n".join(map(str, valid_ids)).encode()).hexdigest(),
            "outer_ids_sha256": hashlib.sha256("\n".join(map(str, outer_ids)).encode()).hexdigest(),
            "inner_predictions_sha256": digest_frame(inner_frame[canonical]),
            "outer_predictions_sha256": digest_frame(outer_frame[canonical]),
        }

    report = {
        "experiment_id": "V403",
        "status": "completed",
        "baseline_id": "V321.joint",
        "models": MODELS,
        "canonical_columns": [f"{model}__{target}" for model in MODELS for target in T],
        "folds": audit,
        "inner_rows": sum(len(frame) for frame in all_inner),
        "outer_rows": sum(len(frame) for frame in all_outer),
        "permutation_invariant": True,
        "runtime_seconds": time.perf_counter() - started,
        "publication": "HOLD",
    }
    (OUT / "run_status.json").write_text(json.dumps(report, indent=2) + "\n")
    add_diagnostic(
        "V403", "V321.joint", "shared nested OOF for V309/V317/V321/V322",
        report["runtime_seconds"], "experiments/results/V403/run_status.json",
        "Common inner windows; no duplicates, overlap, or own-label training.",
    )
    import subprocess, sys
    subprocess.run([sys.executable, str(ROOT / "scripts/update_metrics_summary.py")], check=True)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
