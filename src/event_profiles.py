"""Lagged neutral event-code profiles built from completed prior matches only."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tqdm.auto import tqdm

from src.feature_state import REQUIRED_MATCH_COLUMNS


def aggregate_completed_events(
    event_path: str,
    matches: pd.DataFrame,
    *,
    batch_size: int = 1_000_000,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Aggregate only events whose timestamps precede the match availability gate.

    ``event_time`` is not treated as a publication timestamp.  This function
    merely enforces the additional conservative condition required by the E006
    scenario: an event after the synthetic result-availability time cannot be
    used in the profile for that match.
    """
    required = ["match_id", "availability_time"]
    missing = [column for column in required if column not in matches.columns]
    if missing:
        raise ValueError(f"Missing match availability columns: {', '.join(missing)}")
    availability = matches.loc[:, required].copy()
    if availability["match_id"].isna().any() or not availability["match_id"].is_unique:
        raise ValueError("match_id must be non-null and unique")
    availability["availability_time"] = pd.to_datetime(availability["availability_time"], utc=True, errors="raise")
    availability_by_id = availability.set_index("match_id")["availability_time"]
    allowed_ids = pa.array(availability["match_id"].to_numpy())
    chunks: list[pd.DataFrame] = []
    scanned = retained = 0
    parquet = pq.ParquetFile(event_path)
    total_batches = (parquet.metadata.num_rows + batch_size - 1) // batch_size
    batches = tqdm(
        parquet.iter_batches(batch_size=batch_size, columns=["match_id", "event", "event_time"]),
        total=total_batches,
        desc="E006: scan feed1 events",
        unit="batch",
    )
    for batch in batches:
        scanned += batch.num_rows
        mask = pc.and_(pc.is_in(batch.column("match_id"), value_set=allowed_ids), pc.invert(pc.is_null(batch.column("event"))))
        filtered = batch.filter(mask)
        if not filtered.num_rows:
            continue
        frame = filtered.to_pandas()
        frame["event_time"] = pd.to_datetime(frame["event_time"], utc=True, errors="raise")
        frame["availability_time"] = frame["match_id"].map(availability_by_id)
        frame = frame.loc[frame["event_time"] < frame["availability_time"], ["match_id", "event"]]
        retained += len(frame)
        if not frame.empty:
            chunks.append(frame.groupby(["match_id", "event"], as_index=False, sort=False).size().rename(columns={"size": "count"}))
    if not chunks:
        return pd.DataFrame(columns=["match_id", "event", "count"]), {"scanned_events": scanned, "retained_events": retained}
    counts = pd.concat(chunks, ignore_index=True).groupby(["match_id", "event"], as_index=False, sort=False)["count"].sum()
    return counts, {"scanned_events": scanned, "retained_events": retained}


def select_event_codes(counts: pd.DataFrame, train_match_ids: pd.Index, *, min_train_matches: int, max_codes: int) -> list[str]:
    """Select neutral code names using only matches available before a fold cutoff."""
    if min_train_matches <= 0 or max_codes <= 0:
        raise ValueError("min_train_matches and max_codes must be positive")
    train = counts.loc[counts["match_id"].isin(train_match_ids)]
    frequency = train.groupby("event", sort=True)["match_id"].nunique()
    eligible = frequency.loc[frequency >= min_train_matches].sort_values(ascending=False, kind="stable")
    return [str(code) for code in eligible.head(max_codes).index]


def event_profile_feature_columns(codes: list[str]) -> list[str]:
    return [f"{side}_feed1_{code}_prior_mean" for side in ("home", "away") for code in codes]


def build_lagged_event_profiles(matches: pd.DataFrame, counts: pd.DataFrame, codes: list[str]) -> pd.DataFrame:
    """Create team profiles, predicting equal-kickoff batches before any update."""
    required = [*REQUIRED_MATCH_COLUMNS, "availability_time"]
    missing = [column for column in required if column not in matches.columns]
    if missing:
        raise ValueError(f"Missing required match columns: {', '.join(missing)}")
    if matches["match_id"].isna().any() or not matches["match_id"].is_unique:
        raise ValueError("match_id must be non-null and unique")
    required_counts = ["match_id", "event", "count"]
    missing_counts = [column for column in required_counts if column not in counts.columns]
    if missing_counts:
        raise ValueError(f"Missing event count columns: {', '.join(missing_counts)}")
    selected = counts.loc[counts["event"].astype(str).isin(codes), required_counts].copy()
    selected["event"] = selected["event"].astype(str)
    selected["count"] = pd.to_numeric(selected["count"], errors="raise")
    if (selected["count"] < 0).any() or not np.isfinite(selected["count"]).all():
        raise ValueError("Event counts must be finite and non-negative")
    by_match = {match_id: group.set_index("event")["count"].to_dict() for match_id, group in selected.groupby("match_id", sort=False)}
    ordered = matches.loc[:, required].copy()
    ordered["kickoff_utc"] = pd.to_datetime(ordered["kickoff_utc"], errors="raise")
    ordered["availability_time"] = pd.to_datetime(ordered["availability_time"], errors="raise")
    ordered = ordered.sort_values(["kickoff_utc", "match_id"], kind="stable")
    totals: dict[object, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    observations: dict[object, int] = defaultdict(int)
    pending = ordered.iloc[0:0].copy()
    rows: list[dict[str, object]] = []
    kickoff_groups = ordered.groupby("kickoff_utc", sort=False)
    for kickoff, batch in tqdm(
        kickoff_groups,
        total=ordered["kickoff_utc"].nunique(),
        desc="E006: build lagged event profiles",
        unit="kickoff",
    ):
        due = pending.loc[pending["availability_time"] < kickoff]
        for match in due.to_dict(orient="records"):
            profile = by_match.get(match["match_id"])
            if profile is not None:
                for team in (match["home_team_id"], match["away_team_id"]):
                    observations[team] += 1
                    for code in codes:
                        totals[team][code] += float(profile.get(code, 0.0))
        pending = pending.loc[~pending["match_id"].isin(due["match_id"])]
        for match in batch.to_dict(orient="records"):
            row: dict[str, object] = {"match_id": match["match_id"]}
            for side, team in (("home", match["home_team_id"]), ("away", match["away_team_id"])):
                n = observations[team]
                for code in codes:
                    row[f"{side}_feed1_{code}_prior_mean"] = np.nan if n == 0 else totals[team][code] / n
            rows.append(row)
        pending = pd.concat([pending, batch], ignore_index=True)
    return pd.DataFrame(rows).sort_values("match_id", kind="stable").reset_index(drop=True)
