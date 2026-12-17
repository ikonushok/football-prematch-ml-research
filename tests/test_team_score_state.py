import unittest
import numpy as np
import pandas as pd

from src.feature_state import TARGETS
from src.team_score_state import build_score_states


class TestTeamScoreState(unittest.TestCase):
    def fixture(self):
        dates = pd.to_datetime(["2025-01-01 10:00", "2025-01-02 10:00", "2025-01-03 10:00"])
        frame = pd.DataFrame({"match_id": [1,2,3], "kickoff_utc": dates,
            "availability_time": dates + pd.Timedelta(hours=3),
            "home_team_id": [1,1,1], "away_team_id": [2,3,2]})
        for i,t in enumerate(TARGETS):
            frame[t] = [i+1, i+2, i+3]
        priors = pd.DataFrame({f"{t}_prior": [2.] * 3 for t in TARGETS}, index=pd.Index([1,2,3]))
        return frame, priors

    def test_strict_availability_and_future_invariance(self):
        data, priors = self.fixture()
        data.loc[0, "availability_time"] = data.loc[1, "kickoff_utc"]
        features, means = build_score_states(data, priors, step=.05)
        np.testing.assert_array_equal(features.loc[2], np.zeros(8))
        data.loc[2, list(TARGETS)] = 100
        f2, m2 = build_score_states(data, priors, step=.05)
        pd.testing.assert_frame_equal(features, f2)
        pd.testing.assert_frame_equal(means, m2)

    def test_zero_step_and_order(self):
        data, priors = self.fixture()
        f, p = build_score_states(data, priors, step=0, half_life_days=180)
        self.assertTrue((f.to_numpy() == 0).all())
        self.assertTrue((p.to_numpy() == 2).all())
        f2, p2 = build_score_states(data.iloc[::-1], priors, step=0, half_life_days=180)
        pd.testing.assert_frame_equal(f.sort_index(), f2.sort_index())
        pd.testing.assert_frame_equal(p.sort_index(), p2.sort_index())

    def test_innovation_updates_attack_and_defence(self):
        data, priors = self.fixture()
        features, means = build_score_states(data, priors, step=.05)
        self.assertLess(features.loc[2, "score_home_goals_attack"], 0)
        self.assertGreater(features.loc[2, "score_home_corners_attack"], 0)
        self.assertTrue((means.to_numpy() > 0).all())
