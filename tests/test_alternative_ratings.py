import unittest
import pandas as pd
import numpy as np
from src.alternative_ratings import ratings,graph


class Tests(unittest.TestCase):
    def test_boundary(self):
        t=pd.to_datetime(["2025-01-31 21:00","2025-02-01 00:00","2025-02-01 01:00","2025-03-01 00:00"])
        d=pd.DataFrame(dict(match_id=range(4),kickoff_utc=t,availability_time=t+pd.Timedelta(hours=3),
            home_team_id=1,away_team_id=2,league_id=[1,1,2,2],home_goals_90=2,away_goals_90=0))
        g,s=ratings(d)
        self.assertEqual(s.history_n.tolist(),[0,0,1,3])
        self.assertTrue(s.league_change.iloc[2])
        for x in g.values():
            np.testing.assert_allclose(x.iloc[0],x.iloc[1])
        self.assertEqual(g["massey"].iloc[2,0],0)
        self.assertGreater(g["pagerank"].iloc[3,0],1)
        d.loc[3,"home_goals_90"]=99
        for k,x in ratings(d)[0].items():
            pd.testing.assert_frame_equal(x,g[k])

    def test_draw(self):
        g=graph(np.array([[1,2]]),np.array([[0,0]]))
        np.testing.assert_allclose(g[1],[1,0])
