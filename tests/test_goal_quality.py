import unittest

import pandas as pd

from src.goal_quality import goal_blocks
from src.team_statistics import build_team_statistics


class GoalHistoryTest(unittest.TestCase):
    def test_strict_release_and_opponent(self):
        d = pd.DataFrame(dict(match_id=range(4), league_id=1, home_team_id=1, away_team_id=2,
                              kickoff_utc=pd.Timestamp("2025-01-01")+pd.to_timedelta([0,3,4,8],unit="h"),
                              home_goals_90=1, away_goals_90=0, xg_h=2., xg_a=1.,
                              shots_h=10., shots_a=5.))
        d["availability_time"] = d.kickoff_utc + pd.Timedelta(hours=3)
        def build():
            prior, _ = build_team_statistics(d, ["xg"])
            return goal_blocks(d, prior)
        q, adjusted = build()
        self.assertTrue(q.loc[1].isna().all())
        self.assertAlmostEqual(q.loc[2,"stat_quality_home_for"], .2)
        self.assertTrue(adjusted.loc[2].isna().all())
        self.assertTrue(adjusted.loc[3].notna().all())
        d.loc[1:, ["xg_h","home_goals_90","shots_a"]] = 9
        after, changed = build()
        pd.testing.assert_frame_equal(q.iloc[:3], after.iloc[:3])
        pd.testing.assert_frame_equal(adjusted.iloc[:3], changed.iloc[:3])
