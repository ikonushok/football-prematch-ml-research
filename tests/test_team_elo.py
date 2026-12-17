import unittest
import numpy as np
import pandas as pd

from src.team_elo import build_team_elo


class TestTeamElo(unittest.TestCase):
    def fixture(self):
        dates = pd.to_datetime(["2025-01-01 10:00", "2025-01-02 10:00", "2025-01-03 10:00"])
        return pd.DataFrame({"match_id": [1, 2, 3], "kickoff_utc": dates,
                             "availability_time": dates + pd.Timedelta(hours=3),
                             "home_team_id": [1, 1, 1], "away_team_id": [2, 3, 2],
                             "home_goals_90": [4, 0, 1], "away_goals_90": [0, 1, 1]})

    def test_strict_gate_and_future_invariance(self):
        data = self.fixture()
        data.loc[0, "availability_time"] = data.loc[1, "kickoff_utc"]
        first = build_team_elo(data)
        self.assertEqual(first["elo_result"].loc[2, "elo_result_home"], 1500)
        data.loc[2, "home_goals_90"] = 20
        second = build_team_elo(data)
        for name in first:
            pd.testing.assert_frame_equal(first[name], second[name])
        self.assertGreater(first["elo_margin"].loc[3, "elo_margin_home"], 1500)

    def test_order_and_zero_sum(self):
        data = self.fixture()
        a, b = build_team_elo(data), build_team_elo(data.iloc[::-1])
        for name in a:
            pd.testing.assert_frame_equal(a[name].sort_index(), b[name].sort_index())
        data.loc[0, "away_goals_90"] = np.nan
        self.assertEqual(build_team_elo(data)["elo_result"].loc[2, "elo_result_home"], 1500)
