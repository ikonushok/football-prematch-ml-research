"""Evaluate common-OOF mixtures of the four near-equivalent leaders."""
import json
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from v3_oof import T, errors, h, joint, results, six
from v3_registry import control, register


MODELS = ["V309", "V317", "V321", "V322"]


def matrix(frame):
    return np.stack(
        [frame[[f"{model}__{target}" for target in T]].to_numpy(float) for model in MODELS],
        axis=2,
    )


def prediction(tag, fold, ids):
    experiment, variant = tag.split(".")
    frame = pd.read_parquet(results / experiment / f"F{fold}.parquet").loc[ids]
    return frame[[f"{variant}__{target}" for target in T]].set_axis(T, axis=1).to_numpy(float)


def frame(fold, variants):
    ids = next(iter(variants.values())).index
    base = control()
    out = h.loc[ids, T + ["kickoff_utc"]].copy()
    leader = prediction(base, fold, ids)
    for target, values in zip(T, leader.T):
        out[f"leader__{target}"] = values
    for name, values in variants.items():
        for target, column in zip(T, values.to_numpy(float).T):
            out[f"{name}__{target}"] = column
    return out


def shared_weights(y, x, groups):
    n = x.shape[2]
    initial = np.full((len(groups), n), 1 / n)
    norm = np.maximum(errors(y, x.mean(2)), 1e-8)

    def objective(flat):
        weights = flat.reshape(len(groups), n)
        pred = np.empty_like(y)
        for group, targets in enumerate(groups):
            pred[:, targets] = np.einsum("ijk,k->ij", x[:, targets], weights[group])
        return (errors(y, pred) / norm).mean() + 0.001 * ((weights - 1 / n) ** 2).sum()

    fit = minimize(
        objective,
        initial.ravel(),
        method="SLSQP",
        bounds=[(0, 1)] * initial.size,
        constraints={
            "type": "eq",
            "fun": lambda flat: flat.reshape(len(groups), n).sum(1) - 1,
        },
        options={"maxiter": 200, "ftol": 1e-9},
    )
    if not fit.success:
        raise ValueError(fit.message)
    return fit.x.reshape(len(groups), n)


def apply_groups(x, weights, groups):
    pred = np.empty(x.shape[:2])
    for group, targets in enumerate(groups):
        pred[:, targets] = np.einsum("ijk,k->ij", x[:, targets], weights[group])
    return pred


def load(fold):
    inner = pd.read_parquet(results / "V403" / f"inner_F{fold}.parquet")
    outer = pd.read_parquet(results / "V403" / f"outer_F{fold}.parquet")
    return inner, outer, h.loc[inner.index, T].to_numpy(float)


def run_v404():
    tick = time.perf_counter()
    frames = []
    bias = {}
    for fold in (1, 2, 3):
        _, outer, _ = load(fold)
        x = matrix(outer)
        variants = {
            "equal4": x.mean(2),
            "half317": x[:, :, [2, 1]].mean(2),
            "half322": x[:, :, [2, 3]].mean(2),
        }
        truth = h.loc[outer.index, T].to_numpy(float)
        bias[str(fold)] = {
            name: np.nanmean(values - truth, axis=0).tolist() for name, values in variants.items()
        }
        frames.append(frame(fold, {name: pd.DataFrame(value, index=outer.index, columns=T) for name, value in variants.items()}))
    register("V404", "Simple mixtures of four leaders", time.perf_counter() - tick,
             {"bias": bias}, frames, ["equal4", "half317", "half322"], baseline=control())


def run_v405():
    tick = time.perf_counter()
    frames, learned = [], {}
    for fold in (1, 2, 3):
        inner, outer, y = load(fold)
        a, b = matrix(inner), matrix(outer)
        global_w = shared_weights(y, a, [[0, 1, 2, 3]])
        pair_w = shared_weights(y, a, [[0, 1], [2, 3]])
        specialty = np.column_stack([b[:, :2, 0], b[:, 2:, 1]])
        variants = {
            "specialty": specialty,
            "global": apply_groups(b, global_w, [[0, 1, 2, 3]]),
            "pairs": apply_groups(b, pair_w, [[0, 1], [2, 3]]),
        }
        learned[str(fold)] = {"global": global_w.tolist(), "pairs": pair_w.tolist()}
        frames.append(frame(fold, {name: pd.DataFrame(value, index=outer.index, columns=T) for name, value in variants.items()}))
    register("V405", "Target and target-pair specialization", time.perf_counter() - tick,
             {"weights": learned}, frames, list(variants), baseline=control())


def reconcile(base, total, kind, alpha):
    out = base.copy()
    for start in (0, 2):
        pair = base[:, start:start + 2]
        target_total = (1 - alpha) * pair.sum(1) + alpha * total[:, start:start + 2].sum(1)
        if kind == "proportional":
            out[:, start:start + 2] = pair * (target_total / pair.sum(1))[:, None]
        else:
            difference = np.clip(pair[:, 0] - pair[:, 1], -target_total, target_total)
            out[:, start] = (target_total + difference) / 2
            out[:, start + 1] = (target_total - difference) / 2
    return out


def run_v406():
    tick = time.perf_counter()
    frames, selected = [], {}
    for fold in (1, 2, 3):
        inner, outer, y = load(fold)
        a, b = matrix(inner), matrix(outer)
        base_a, base_b = a[:, :, 2], b[:, :, 2]
        tempo_a, tempo_b = a[:, :, 3], b[:, :, 3]
        variants = {}
        selected[str(fold)] = {}
        for kind in ("proportional", "difference"):
            candidates = {
                alpha: reconcile(base_a, tempo_a, kind, alpha) for alpha in (0.25, 0.5, 0.75, 1.0)
            }
            alpha = min(candidates, key=lambda value: (errors(y, candidates[value]) / np.maximum(errors(y, base_a), 1e-8)).mean())
            variants[kind] = reconcile(base_b, tempo_b, kind, alpha)
            selected[str(fold)][kind] = alpha
            for start in (0, 2):
                expected = (1 - alpha) * base_b[:, start:start + 2].sum(1) + alpha * tempo_b[:, start:start + 2].sum(1)
                np.testing.assert_allclose(variants[kind][:, start:start + 2].sum(1), expected, atol=1e-12)
            if (variants[kind] < 0).any():
                raise ValueError("negative reconciled count")
        weights = shared_weights(y, a, [[0, 1], [2, 3]])
        variants["joint10"] = apply_groups(b, weights, [[0, 1], [2, 3]])
        selected[str(fold)]["joint10"] = weights.tolist()
        frames.append(frame(fold, {name: pd.DataFrame(value, index=outer.index, columns=T) for name, value in variants.items()}))
    register("V406", "Total reconciliation with nested strength selection", time.perf_counter() - tick,
             {"selected": selected, "sum_equality_atol": 1e-12}, frames, list(variants), baseline=control())


def run_v407():
    tick = time.perf_counter()
    frames, learned = [], {}
    for fold in (1, 2, 3):
        inner, outer, y = load(fold)
        a, b = matrix(inner), matrix(outer)
        full, full_w = joint(y, a, b)
        variants = {"full": full}
        learned[str(fold)] = {"full": full_w}
        for index, model in enumerate(MODELS):
            value, fitted = joint(y, np.delete(a, index, 2), np.delete(b, index, 2))
            variants[f"drop_{model}"] = value
            learned[str(fold)][f"drop_{model}"] = fitted
        frames.append(frame(fold, {name: pd.DataFrame(value, index=outer.index, columns=T) for name, value in variants.items()}))
    register("V407", "Four-leader stack and drop-one attribution", time.perf_counter() - tick,
             {"weights": learned}, frames, list(variants), baseline=control())


if __name__ == "__main__":
    for function in (run_v404, run_v405, run_v406, run_v407):
        function()
