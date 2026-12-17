"""Chronological, batch-before-update construction of state features."""

from __future__ import annotations

import pandas as pd

from src.feature_state import FeatureState, REQUIRED_MATCH_COLUMNS, TARGETS


def build_point_in_time_features(matches: pd.DataFrame) -> pd.DataFrame:
    """Build state features without allowing same/future match results.

    ``matches`` must already have an explicit ``availability_time``. Results
    with ``availability_time == kickoff`` remain unavailable for that batch;
    only strictly earlier availability is admitted.
    """
    required = REQUIRED_MATCH_COLUMNS + TARGETS + ("availability_time",)
    missing = [column for column in required if column not in matches.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if matches["match_id"].isna().any() or not matches["match_id"].is_unique:
        raise ValueError("match_id must be non-null and unique")

    ordered = matches.copy()
    ordered["kickoff_utc"] = pd.to_datetime(ordered["kickoff_utc"], errors="raise")
    ordered["availability_time"] = pd.to_datetime(ordered["availability_time"], errors="raise")
    if ordered[["kickoff_utc", "availability_time"]].isna().any().any():
        raise ValueError("kickoff_utc and availability_time must not be null")
    ordered = ordered.sort_values(["kickoff_utc", "match_id"], kind="stable")

    state = FeatureState()
    pending = ordered.iloc[0:0].copy()
    output: list[pd.DataFrame] = []

    for kickoff, batch in ordered.groupby("kickoff_utc", sort=False):
        due = pending.loc[pending["availability_time"] < kickoff]
        if not due.empty:
            state.update(due, as_of=kickoff)
            pending = pending.loc[~pending["match_id"].isin(due["match_id"])]
        output.append(state.snapshot_batch(batch))
        pending = pd.concat([pending, batch], ignore_index=True)

    return pd.concat(output, ignore_index=True).sort_values("match_id", kind="stable").reset_index(drop=True)


def build_frozen_evaluation_features(matches: pd.DataFrame, evaluation: pd.DataFrame, *, cutoff: object) -> pd.DataFrame:
    """Snapshot one immutable feature state at ``cutoff`` for evaluation rows."""
    required = REQUIRED_MATCH_COLUMNS + TARGETS + ("availability_time",)
    missing = [column for column in required if column not in matches.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if evaluation["match_id"].isna().any() or not evaluation["match_id"].is_unique:
        raise ValueError("Evaluation match_id must be non-null and unique")
    cutoff_time = pd.Timestamp(cutoff)
    normalized = matches.copy()
    normalized["kickoff_utc"] = pd.to_datetime(normalized["kickoff_utc"], errors="raise")
    normalized["availability_time"] = pd.to_datetime(normalized["availability_time"], errors="raise")
    history = normalized.loc[(normalized["kickoff_utc"] < cutoff_time) & (normalized["availability_time"] < cutoff_time)].copy()
    state = FeatureState()
    if not history.empty:
        state.update(history.sort_values(["availability_time", "match_id"], kind="stable"), as_of=cutoff_time)
    ordered = evaluation.copy()
    ordered["kickoff_utc"] = pd.to_datetime(ordered["kickoff_utc"], errors="raise")
    rows = []
    for _, batch in ordered.sort_values(["kickoff_utc", "match_id"], kind="stable").groupby("kickoff_utc", sort=False):
        rows.append(state.snapshot_batch(batch))
    if not rows:
        return pd.DataFrame(columns=FeatureState.feature_columns())
    return pd.concat(rows, ignore_index=True).sort_values("match_id", kind="stable").reset_index(drop=True)
