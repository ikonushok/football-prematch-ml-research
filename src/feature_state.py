"""Point-in-time team-history state for pre-match features.

This module deliberately does not infer result availability from kickoff or
event timestamps. A result can enter the state only when its caller supplies
an explicit ``availability_time`` strictly before the caller's ``as_of``.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd


TARGETS = (
    "home_goals_90",
    "away_goals_90",
    "home_corners_90",
    "away_corners_90",
)
REQUIRED_MATCH_COLUMNS = (
    "match_id",
    "kickoff_utc",
    "home_team_id",
    "away_team_id",
)


class AvailabilityError(ValueError):
    """Raised when a result is not safely available at an evaluation time."""


def _timestamp(value: object) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp):
        raise AvailabilityError("Timestamp must not be null")
    return timestamp


class FeatureState:
    """Mutable, deterministic history of results available before a cutoff.

    ``snapshot_batch`` is read-only and accepts exactly one kickoff group.
    The caller must obtain all predictions for that batch before calling
    ``update`` with later-available results.
    """

    def __init__(self) -> None:
        self._seen_match_ids: set[object] = set()
        self._team = defaultdict(self._empty_team_state)
        self._league = defaultdict(self._empty_league_state)
        self._global = self._empty_league_state()

    @staticmethod
    def _empty_team_state() -> dict[str, float]:
        state = {
            "matches": 0.0,
            "goals_for": 0.0,
            "goals_against": 0.0,
            "corners_for": 0.0,
            "corners_against": 0.0,
        }
        for kind in ("goals", "corners"):
            for direction in ("for", "against"):
                state[f"{kind}_{direction}_n"] = 0.0
        for venue in ("home", "away"):
            for kind in ("goals", "corners"):
                for direction in ("for", "against"):
                    state[f"{venue}_{kind}_{direction}"] = 0.0
                    state[f"{venue}_{kind}_{direction}_n"] = 0.0
        return state

    @staticmethod
    def _empty_league_state() -> dict[str, float]:
        state = {"matches": 0.0, **{target: 0.0 for target in TARGETS}}
        state.update({f"{target}_n": 0.0 for target in TARGETS})
        return state

    @staticmethod
    def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...]) -> None:
        missing = [column for column in columns if column not in frame.columns]
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(missing)}")

    @staticmethod
    def _validate_unique_ids(frame: pd.DataFrame) -> None:
        if frame["match_id"].isna().any() or not frame["match_id"].is_unique:
            raise ValueError("match_id must be non-null and unique")

    def snapshot_batch(self, matches: pd.DataFrame) -> pd.DataFrame:
        """Return history features for one equal-kickoff prediction batch.

        Result columns in ``matches`` are ignored intentionally, preventing a
        current target from changing its own pre-match features.
        """
        self._require_columns(matches, REQUIRED_MATCH_COLUMNS)
        self._validate_unique_ids(matches)
        if matches.empty:
            return pd.DataFrame(columns=self.feature_columns())

        kickoff = pd.to_datetime(matches["kickoff_utc"], errors="raise")
        if kickoff.isna().any() or kickoff.nunique() != 1:
            raise ValueError("snapshot_batch requires one non-null kickoff group")

        rows: list[dict[str, object]] = []
        has_league = "league_id" in matches.columns
        for match in matches.to_dict(orient="records"):
            match_id = match["match_id"]
            kickoff_utc = match["kickoff_utc"]
            home_team_id = match["home_team_id"]
            away_team_id = match["away_team_id"]
            if pd.isna(home_team_id) or pd.isna(away_team_id) or home_team_id == away_team_id:
                raise ValueError("Each match requires two distinct non-null teams")
            home = self._team[home_team_id]
            away = self._team[away_team_id]
            league_id = match.get("league_id") if has_league else np.nan
            league = self._league[league_id] if not pd.isna(league_id) else None
            row: dict[str, object] = {
                "match_id": match_id,
                "kickoff_utc": kickoff_utc,
                "home_team_id": home_team_id,
                "away_team_id": away_team_id,
                "league_id": league_id,
            }
            self._add_team_features(row, "home", home)
            self._add_team_features(row, "away", away)
            self._add_venue_features(row, "home", home, venue="home")
            self._add_venue_features(row, "away", away, venue="away")
            self._add_prior_features(row, league)
            rows.append(row)
        return pd.DataFrame(rows, columns=self.feature_columns())

    @staticmethod
    def _add_team_features(row: dict[str, object], prefix: str, state: dict[str, float]) -> None:
        n = state["matches"]
        row[f"{prefix}_history_matches"] = int(n)
        for kind in ("goals", "corners"):
            for direction in ("for", "against"):
                total = state[f"{kind}_{direction}"]
                observed = state[f"{kind}_{direction}_n"]
                row[f"{prefix}_{kind}_{direction}_n"] = int(observed)
                row[f"{prefix}_{kind}_{direction}_sum"] = total
                row[f"{prefix}_{kind}_{direction}_mean"] = np.nan if observed == 0 else total / observed

    @staticmethod
    def _add_venue_features(row: dict[str, object], prefix: str, state: dict[str, float], *, venue: str) -> None:
        for kind in ("goals", "corners"):
            for direction in ("for", "against"):
                key = f"{venue}_{kind}_{direction}"
                observed = state[f"{key}_n"]
                row[f"{prefix}_venue_{kind}_{direction}_n"] = int(observed)
                row[f"{prefix}_venue_{kind}_{direction}_mean"] = np.nan if observed == 0 else state[key] / observed

    def _add_prior_features(self, row: dict[str, object], league: dict[str, float] | None) -> None:
        league_n = 0.0 if league is None else league["matches"]
        row["league_history_matches"] = int(league_n)
        row["global_history_matches"] = int(self._global["matches"])
        for target in TARGETS:
            target_league_n = 0.0 if league is None else league[f"{target}_n"]
            global_n = self._global[f"{target}_n"]
            league_mean = np.nan if target_league_n == 0 else league[target] / target_league_n
            global_mean = np.nan if global_n == 0 else self._global[target] / global_n
            row[f"league_{target}_n"] = int(target_league_n)
            row[f"global_{target}_n"] = int(global_n)
            row[f"league_{target}_mean"] = league_mean
            row[f"global_{target}_mean"] = global_mean
            row[f"{target}_prior"] = league_mean if np.isfinite(league_mean) else global_mean

    @staticmethod
    def feature_columns() -> list[str]:
        columns = list(REQUIRED_MATCH_COLUMNS) + ["league_id"]
        for prefix in ("home", "away"):
            columns.append(f"{prefix}_history_matches")
            for kind in ("goals", "corners"):
                for direction in ("for", "against"):
                    columns.extend((f"{prefix}_{kind}_{direction}_n", f"{prefix}_{kind}_{direction}_sum", f"{prefix}_{kind}_{direction}_mean"))
                    columns.extend((f"{prefix}_venue_{kind}_{direction}_n", f"{prefix}_venue_{kind}_{direction}_mean"))
        columns.extend(("league_history_matches", "global_history_matches"))
        for target in TARGETS:
            columns.extend((f"league_{target}_n", f"global_{target}_n", f"league_{target}_mean", f"global_{target}_mean", f"{target}_prior"))
        return columns

    def update(self, completed_matches: pd.DataFrame, *, as_of: object) -> None:
        """Add a batch of completed results known strictly before ``as_of``.

        The operation validates the complete batch before changing state, so a
        bad row cannot leave a partially updated history.
        """
        required = REQUIRED_MATCH_COLUMNS + TARGETS + ("availability_time",)
        self._require_columns(completed_matches, required)
        self._validate_unique_ids(completed_matches)
        if completed_matches.empty:
            return

        cutoff = _timestamp(as_of)
        checked: list[tuple[object, object, object, object, float | None, float | None, float | None, float | None]] = []
        has_league = "league_id" in completed_matches.columns
        for row in completed_matches.to_dict(orient="records"):
            match_id = row["match_id"]
            kickoff = row["kickoff_utc"]
            home = row["home_team_id"]
            away = row["away_team_id"]
            hg, ag, hc, ac = (row[target] for target in TARGETS)
            available = row["availability_time"]
            league_id = row.get("league_id") if has_league else np.nan
            if match_id in self._seen_match_ids:
                raise ValueError(f"match_id already added to state: {match_id}")
            if pd.isna(home) or pd.isna(away) or home == away:
                raise ValueError("Each match requires two distinct non-null teams")
            kickoff_time, availability_time = _timestamp(kickoff), _timestamp(available)
            if not kickoff_time < availability_time:
                raise AvailabilityError("availability_time must be strictly after kickoff_utc")
            if not availability_time < cutoff:
                raise AvailabilityError("availability_time must be strictly before as_of")
            values: list[float | None] = []
            for value in (hg, ag, hc, ac):
                if pd.isna(value):
                    values.append(None)
                    continue
                numeric = float(value)
                if not np.isfinite(numeric) or numeric < 0 or numeric != int(numeric):
                    raise ValueError("Observed targets must be finite non-negative integers")
                values.append(numeric)
            # A row with no observed targets carries no result information.
            # It remains in the canonical match table but cannot change state.
            if not any(value is not None for value in values):
                continue
            checked.append((match_id, home, away, league_id, *values))

        for match_id, home, away, league_id, hg, ag, hc, ac in checked:
            self._update_team(home, hg, ag, hc, ac, venue="home")
            self._update_team(away, ag, hg, ac, hc, venue="away")
            self._update_priors(league_id, hg, ag, hc, ac)
            self._seen_match_ids.add(match_id)

    def _update_team(self, team_id: object, goals_for: float | None, goals_against: float | None, corners_for: float | None, corners_against: float | None, *, venue: str) -> None:
        state = self._team[team_id]
        state["matches"] += 1
        for key, value in (("goals_for", goals_for), ("goals_against", goals_against), ("corners_for", corners_for), ("corners_against", corners_against)):
            if value is not None:
                state[key] += value
                state[f"{key}_n"] += 1
                venue_key = f"{venue}_{key}"
                state[venue_key] += value
                state[f"{venue_key}_n"] += 1

    def _update_priors(self, league_id: object, hg: float | None, ag: float | None, hc: float | None, ac: float | None) -> None:
        values = dict(zip(TARGETS, (hg, ag, hc, ac)))
        for state in (self._global, None if pd.isna(league_id) else self._league[league_id]):
            if state is None:
                continue
            state["matches"] += 1
            for target, value in values.items():
                if value is not None:
                    state[target] += value
                    state[f"{target}_n"] += 1
