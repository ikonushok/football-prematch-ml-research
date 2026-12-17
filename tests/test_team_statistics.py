import unittest
import numpy as np
import pandas as pd

from src.team_statistics import build_team_statistics


class TestTeamStatistics(unittest.TestCase):
    def fixture(self):
        dates = pd.to_datetime(["2025-01-01 10:00", "2025-01-02 10:00", "2025-01-03 10:00"])
        return pd.DataFrame({"match_id": [1,2,3], "kickoff_utc": dates,
            "availability_time": dates + pd.Timedelta(hours=3), "league_id": [5]*3,
            "home_team_id": [1,1,1], "away_team_id": [2,3,2],
            "xg_h": [2., np.nan, 3.], "xg_a": [1., 4., 2.]})

    def test_strict_gate_and_future_mutation(self):
        data = self.fixture()
        data.loc[0, "availability_time"] = data.loc[1, "kickoff_utc"]
        values, counts = build_team_statistics(data, ["xg"])
        self.assertEqual(counts.loc[2, "stat_xg_home_for_history"], 0)
        data.loc[2, "xg_h"] = 100
        v2, c2 = build_team_statistics(data, ["xg"])
        pd.testing.assert_frame_equal(values, v2)
        pd.testing.assert_frame_equal(counts, c2)

    def test_missing_is_not_zero_and_order_invariant(self):
        data = self.fixture()
        values, counts = build_team_statistics(data, ["xg"])
        _, reverse = build_team_statistics(data.iloc[::-1], ["xg"])
        pd.testing.assert_frame_equal(counts.sort_index(), reverse.sort_index())
        self.assertAlmostEqual(counts.loc[3, "stat_xg_home_for_history"], np.log1p(2**(-2/90)))
        self.assertGreater(values.loc[3, "stat_xg_home_for"], 0)
