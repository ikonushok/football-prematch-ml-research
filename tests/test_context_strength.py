import unittest
import pandas as pd
from src.match_context import build_match_context
from src.context_strength import build_context_strength


class TestContextStrength(unittest.TestCase):
    def test_strict_gate_and_future_mutation(self):
        t = pd.date_range("2025-01-01", periods=4)
        d = pd.DataFrame({"match_id": [1,2,3,4], "kickoff_utc": t,
            "availability_time": t + pd.Timedelta(hours=3), "home_team_id": [1,2,1,1],
            "away_team_id": [2,3,3,2], "league_id": [1]*4, "season_id": [1]*4,
            "home_goals_90": [2,1,0,1], "away_goals_90": [0,0,1,0]})
        d.loc[0, "availability_time"] = t[1]
        def make(x):
            return build_context_strength(x, build_match_context(x)["season"])
        before = make(d)
        self.assertTrue(pd.isna(before["rank"].loc[2, "ctx_away_rank_proxy"]))
        d.loc[3, "home_goals_90"] = 20
        after = make(d)
        for k in before:
            pd.testing.assert_frame_equal(before[k], after[k])
