"""V521: final ensemble across close v5 leaders.

Members: winner variants of V517, V508W, V509, V417S1 plus their close
siblings. Weight learning uses a chronological inner window per fold: for
folds 2 and 3 the previous fold's outer predictions cover the inner window
(inner ids have kickoff in the last month of the training period, therefore
they belong to the previous fold's evaluation frame). Fold 1 has no earlier
fold, so learned-weight variants fall back to equal weights there (recorded
in the audit). Selection never touches the current fold's outer labels.
"""
import time

import numpy as np
import pandas as pd

from v3_oof import T, h, joint, results
from v3_registry import control, register
from run_v404_v407 import prediction, frame, shared_weights, apply_groups


MEMBERS = [
    "V517.blend10", "V517.sequence",
    "V508W.fixed01", "V508W.global",
    "V509.blend10", "V509.empirical_bayes",
    "V417S1.eps1e5", "V417S1.eps1e6",
]
GROUPS = [[0, 1], [2, 3]]


def matrix(index, fold):
    return np.stack([prediction(tag, fold, index) for tag in MEMBERS], axis=2)


def run():
    tick = time.perf_counter()
    if control() != "V517.blend10":
        raise ValueError("Frozen control changed: " + str(control()))
    frames, audit = [], {}
    for fold in (1, 2, 3):
        outer = pd.read_parquet(results / "V403" / f"outer_F{fold}.parquet")
        ids = outer.index
        b = matrix(ids, fold)
        y = h.loc[ids, T].to_numpy(float)
        learned = {}
        # Inner window: previous fold's outer predictions (chronologically safe).
        if fold > 1:
            inner_ids = pd.read_parquet(results / "V403" / f"inner_F{fold}.parquet").index
            a = matrix(inner_ids, fold - 1)
            y_in = h.loc[inner_ids, T].to_numpy(float)
            finite = np.isfinite(a).all(axis=2)
            if not finite.all():
                raise ValueError("Non-finite member prediction on inner window")
            full_value, full_w = joint(y_in, a, b)
            pair_w = shared_weights(y_in, a, GROUPS)
            per_target = np.array([int(np.argmin(
                [np.nanmean(np.abs(a[:, j, k] - y_in[:, j])) for k in range(a.shape[2])]
            )) for j in range(4)])
            learned = {
                "joint": np.asarray(full_w).tolist(), "pairs": np.asarray(pair_w).tolist(),
                "per_target_members": [MEMBERS[i] for i in per_target],
            }
            variants = {
                "equal": b.mean(2),
                "joint": full_value,
                "pairs": apply_groups(b, pair_w, GROUPS),
                "specialty": np.column_stack([b[:, j, per_target[j]] for j in range(4)]),
            }
        else:
            variants = {"equal": b.mean(2)}
            for name in ("joint", "pairs", "specialty"):
                variants[name] = b.mean(2)
            learned = {"fallback": "equal weights on fold 1 (no earlier fold for inner window)"}
        for index, tag in enumerate(MEMBERS):
            dropped_value, dropped_w = (
                joint(y_in, np.delete(a, index, 2), np.delete(b, index, 2))
                if fold > 1 else (b.mean(2), None)
            )
            variants[f"drop_{tag.split('.')[0]}"] = dropped_value
            learned[f"drop_{tag.split('.')[0]}"] = (
                np.asarray(dropped_w).tolist() if dropped_w is not None else "equal_fallback"
            )
        # Member diagnostics on outer: per-target MAE and pairwise signed divergence.
        member_mae = {
            tag: [float(np.nanmean(np.abs(b[:, j, k] - y[:, j]))) for j in range(4)]
            for k, tag in enumerate(MEMBERS)
        }
        divergence = {}
        for i in range(len(MEMBERS)):
            for j in range(i + 1, len(MEMBERS)):
                gap = np.nanmean(np.abs(b[:, :, i] - b[:, :, j]))
                corr = np.nanmean([
                    np.corrcoef(b[:, t, i], b[:, t, j])[0, 1] for t in range(4)
                ])
                divergence[f"{MEMBERS[i]}|{MEMBERS[j]}"] = {
                    "mean_abs_gap": float(gap), "mean_pred_corr": float(corr)
                }
        audit[str(fold)] = {
            "inner_rows": int(len(inner_ids)) if fold > 1 else 0,
            "member_mae_outer": member_mae,
            "pairwise": divergence,
            "weights": learned,
        }
        for name, values in variants.items():
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError("Invalid prediction in " + name)
        frames.append(frame(fold, {name: pd.DataFrame(v, index=ids, columns=T) for name, v in variants.items()}))
        print("F" + str(fold), "done", flush=True)
    register("V521", "Final ensemble across close v5 leaders", time.perf_counter() - tick,
             {"members": MEMBERS,
              "limits": "folds 2-3 learn weights on the previous fold's outer predictions covering the "
                        "chronological inner window; fold 1 falls back to equal weights; selection never "
                        "touches current outer labels; reserve = previous leader V517.blend10",
              "folds": audit},
             frames, list(variants), baseline="V517.blend10")


if __name__ == "__main__":
    run()
