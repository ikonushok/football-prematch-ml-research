import unittest

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from src.event_style import style_history


class StyleHistoryTest(unittest.TestCase):
    def test_strict_release_venue_and_league(self):
        d = pd.DataFrame(dict(match_id=range(5), home_team_id=[1, 3, 1, 1, 4],
                              away_team_id=[2, 4, 2, 2, 1], league_id=[1]*5))
        d["kickoff_utc"] = pd.Timestamp("2025-01-01") + pd.to_timedelta([0, 0, 3, 4, 4], unit="h")
        d["availability_time"] = d.kickoff_utc + pd.Timedelta(hours=3)
        counts = csr_matrix([[3, 1, 8], [2, 1, 0], [88, 0, 0], [0, 0, 0], [0, 0, 0]])
        phases = csr_matrix([[4], [2], [88], [0], [0]])
        coverage, x = style_history(d, counts, phases)
        self.assertTrue(x.loc[2].isna().all())
        self.assertEqual(coverage.loc[3, "home_feed1_coverage"], 1)
        self.assertEqual(x.loc[3, "home_home_share"], .75)
        self.assertEqual(x.loc[3, "away_away_share"], .25)
        self.assertEqual(x.loc[3, "home_feed1_bin0_delta"], 1)
        self.assertTrue(np.isnan(x.loc[4, "away_away_share"]))
        self.assertEqual(x.loc[4, "away_feed1_bin0"], 4)

    def test_missing_feed_is_not_zero_tempo(self):
        d = pd.DataFrame(dict(match_id=[1, 2], home_team_id=[1, 1], away_team_id=[2, 2],
                              league_id=[1, 1], kickoff_utc=pd.date_range("2025-01-01", periods=2)))
        d["availability_time"] = d.kickoff_utc + pd.Timedelta(hours=3)
        coverage, x = style_history(d, csr_matrix((2, 3)), csr_matrix((2, 7)))
        self.assertEqual(coverage.iloc[1, 0], 0)
        self.assertTrue(x.isna().all().all())
