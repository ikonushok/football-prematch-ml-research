import unittest
import numpy as np
import pandas as pd

from src.feature_state import TARGETS
from src.team_ewma import build_team_ewma


class TestTeamEwma(unittest.TestCase):
    def fixture(self):
        dates = pd.to_datetime(["2025-01-01 10:00", "2025-01-02 10:00", "2025-01-03 10:00"])
        frame = pd.DataFrame({"match_id": [1, 2, 3], "kickoff_utc": dates,
                              "availability_time": dates + pd.Timedelta(hours=3),
                              "home_team_id": [1, 1, 1], "away_team_id": [2, 3, 2]})
        for i, t in enumerate(TARGETS):
            frame[t] = [i+1, i+3, i+7]
        priors = pd.DataFrame({f"{t}_prior": [2.] * 3 for t in TARGETS}, index=pd.Index([1, 2, 3]))
        return frame, priors

    def test_strict_gate_and_future_invariance(self):
        frame, priors = self.fixture()
        frame.loc[0, "availability_time"] = frame.loc[1, "kickoff_utc"]
        first = build_team_ewma(frame, priors, half_lives=(30,))[30]
        self.assertEqual(first.loc[2, "home_ewma_goals_for_30d"], 2.)
        frame.loc[2, list(TARGETS)] = 100
        second = build_team_ewma(frame, priors, half_lives=(30,))[30]
        np.testing.assert_array_equal(first, second)
        self.assertNotEqual(first.loc[3, "home_ewma_goals_for_30d"], 2.)

    def test_row_order_and_missing(self):
        frame, priors = self.fixture()
        frame.loc[0, TARGETS[0]] = np.nan
        a = build_team_ewma(frame, priors, half_lives=(90,))[90].sort_index()
        b = build_team_ewma(frame.iloc[::-1], priors, half_lives=(90,))[90].sort_index()
        pd.testing.assert_frame_equal(a, b)

    def test_matches_direct_weighted_history(self):
        frame, priors = self.fixture()
        frame.loc[0, "availability_time"] = pd.Timestamp("2025-01-03 09:00")
        frame.loc[1, TARGETS[2]] = np.nan
        result = build_team_ewma(frame, priors, half_lives=(30,))[30]
        for _, query in frame.iterrows():
            for side in ("home", "away"):
                team = query[f"{side}_team_id"]
                for j, (kind, direction) in enumerate(
                        (("goals", "for"), ("goals", "against"), ("corners", "for"), ("corners", "against"))):
                    weighted, count = 0., 0.
                    for _, past in frame.loc[frame.availability_time < query.kickoff_utc].iterrows():
                        if team not in (past.home_team_id, past.away_team_id):
                            continue
                        k = j if team == past.home_team_id else [1, 0, 3, 2][j]
                        value = past[TARGETS[k]]
                        if pd.isna(value):
                            continue
                        weight = 2 ** (-(query.kickoff_utc - past.kickoff_utc).total_seconds() / 86400 / 30)
                        weighted += weight * value
                        count += weight
                    expected = (weighted + 20.) / (count + 10.)
                    self.assertAlmostEqual(result.loc[query.match_id, f"{side}_ewma_{kind}_{direction}_30d"], expected)
