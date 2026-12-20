import unittest
import pandas as pd
import numpy as np
from src.v3_strength import graph_history, states, summaries


class Chronology(unittest.TestCase):
    def test_future_and_equal_release(self):
        dates=pd.to_datetime(['2025-01-01 09:00','2025-01-01 12:00','2025-01-01 12:00',
                              '2025-02-01 12:00','2025-03-01 12:00'])
        d=pd.DataFrame(dict(home_team_id=[1,1,1,1,1],away_team_id=[2,2,2,2,2],
            kickoff_utc=dates,availability_time=dates+pd.Timedelta(hours=3),
            match_id=range(5),league_id=1))
        obs=np.ones((5,2,6))
        for func in [states,summaries,lambda d,y:graph_history(d,y[:,0,0:1]-y[:,1,0:1],['goals'])]:
            ref=func(d,obs)
            y=obs.copy()
            y[0,0]=99
            pd.testing.assert_frame_equal(ref.iloc[:3],func(d,y).iloc[:3])
            y=obs.copy()
            y[3:,0]=99
            pd.testing.assert_frame_equal(ref.iloc[:4],func(d,y).iloc[:4])
