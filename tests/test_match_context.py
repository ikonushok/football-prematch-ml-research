import unittest
import numpy as np
import pandas as pd
from src.match_context import build_match_context


class TestMatchContext(unittest.TestCase):
    def data(self):
        t = pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04"])
        return pd.DataFrame({"match_id": [1,2,3,4], "kickoff_utc": t,
            "availability_time": t + pd.Timedelta(hours=3), "home_team_id": [1,2,1,1],
            "away_team_id": [2,1,3,2], "league_id": [5]*4, "season_id": [6]*4,
            "home_goals_90": [2,1,0,1], "away_goals_90": [0,1,2,0]})

    def test_strict_gate_and_future_mutation(self):
        d = self.data()
        d.loc[0, "availability_time"] = d.loc[1, "kickoff_utc"]
        before = build_match_context(d)
        self.assertEqual(before["h2h"].loc[2, "ctx_h2h_n"], 0)
        d.loc[3, "home_goals_90"] = 100
        after = build_match_context(d)
        for key in before:
            pd.testing.assert_frame_equal(before[key], after[key])

    def test_orientation_and_order(self):
        d = self.data()
        blocks = build_match_context(d)
        rev = build_match_context(d.iloc[::-1])
        for key in blocks:
            pd.testing.assert_frame_equal(blocks[key].sort_index(), rev[key].sort_index())
        self.assertAlmostEqual(blocks["h2h"].loc[2, "ctx_h2h_goal_diff"], -2/6)
        self.assertEqual(blocks["calendar"].loc[2, "ctx_home_venue_change"], 1)
        self.assertEqual(blocks["season"].loc[2, "ctx_home_season_matches"], 1)
        self.assertTrue(np.isnan(blocks["calendar"].loc[1, "ctx_home_rest_days"]))
