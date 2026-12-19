"""Explicit result-availability policies used by point-in-time state.

The default is a conservative modelling scenario, not evidence that the
provider published every result at that time.  Code using it must retain the
availability HOLD until the source contract is confirmed.
"""

from __future__ import annotations

import pandas as pd


DEFAULT_RESULT_DELAY_HOURS = 3


def attach_fixed_result_availability(
    matches: pd.DataFrame,
    *,
    delay_hours: int = DEFAULT_RESULT_DELAY_HOURS,
    kickoff_column: str = "kickoff_utc",
    availability_column: str = "availability_time",
) -> pd.DataFrame:
    """Return a copy with deterministic availability after a positive lag.

    The function refuses to overwrite source-provided availability timestamps.
    """
    if delay_hours <= 0:
        raise ValueError("delay_hours must be positive")
    if kickoff_column not in matches.columns:
        raise ValueError(f"Missing required column: {kickoff_column}")
    if availability_column in matches.columns:
        raise ValueError(f"Refuse to overwrite existing {availability_column}")

    kickoff = pd.to_datetime(matches[kickoff_column], errors="raise")
    if kickoff.isna().any():
        raise ValueError(f"{kickoff_column} must not contain null timestamps")
    result = matches.copy()
    result[availability_column] = kickoff + pd.Timedelta(hours=delay_hours)
    return result


def released_labels(frame, history, decision):
    """Keep only labels available strictly before a model-selection decision."""
    cutoff = pd.Timestamp(decision)
    if pd.isna(cutoff) or not frame.index.is_unique or not history.index.is_unique:
        raise ValueError("Unique match IDs and a valid decision time required")
    times = history.loc[frame.index, "availability_time"]
    return frame.loc[times.notna() & (times < cutoff)].copy()
