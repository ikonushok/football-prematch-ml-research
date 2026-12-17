"""Canonical match membership without copying targets from ``core_matches``."""

from __future__ import annotations

import pandas as pd


MATCH_ID = "match_id"
STRUCTURAL_COLUMNS = (
    "kickoff_utc",
    "league_id",
    "season_id",
    "round",
    "home_team_id",
    "away_team_id",
)


def _validate_ids(frame: pd.DataFrame, name: str) -> None:
    if MATCH_ID not in frame.columns:
        raise ValueError(f"{name} is missing {MATCH_ID}")
    if frame[MATCH_ID].isna().any() or not frame[MATCH_ID].is_unique:
        raise ValueError(f"{name}.{MATCH_ID} must be non-null and unique")


def _same_or_missing(left: pd.Series, right: pd.Series) -> pd.Series:
    """True where values agree or either source has no value."""
    return left.isna() | right.isna() | left.eq(right)


def build_canonical_matches(open_matches: pd.DataFrame, core_matches: pd.DataFrame) -> pd.DataFrame:
    """Return one open-source row per match plus non-feature core membership.

    ``core_matches`` is not a second training source: its targets and other
    values never overwrite ``open_matches``. ``is_core_match`` is evaluation
    metadata and must not be passed to a model as a feature.
    """
    _validate_ids(open_matches, "open_matches")
    _validate_ids(core_matches, "core_matches")

    open_ids = pd.Index(open_matches[MATCH_ID])
    unknown = pd.Index(core_matches[MATCH_ID]).difference(open_ids)
    if not unknown.empty:
        raise ValueError(f"core_matches contains IDs absent from open_matches: {unknown[:5].tolist()}")

    comparable = [column for column in STRUCTURAL_COLUMNS if column in open_matches and column in core_matches]
    if comparable:
        left = open_matches.set_index(MATCH_ID)[comparable]
        right = core_matches.set_index(MATCH_ID).loc[core_matches[MATCH_ID], comparable]
        for column in comparable:
            consistent = _same_or_missing(left.loc[right.index, column], right[column])
            if not consistent.all():
                bad_ids = right.index[~consistent][:5].tolist()
                raise ValueError(f"Structural mismatch in {column} for match_id: {bad_ids}")

    canonical = open_matches.copy()
    canonical["is_core_match"] = canonical[MATCH_ID].isin(core_matches[MATCH_ID]).astype(bool)
    return canonical
