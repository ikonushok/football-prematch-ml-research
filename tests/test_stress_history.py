import unittest
import pandas as pd
from src.stress_history import shifted, rebuild_base
from src.temporal_features import build_point_in_time_features
from src.poisson_gbdt import default_gbdt_feature_columns
from src.count_metrics import TARGETS


class StressHistoryTest(unittest.TestCase):
    def test_release_boundary_and_replay(self):
        start = pd.Timestamp("2025-03-01")
        end = start + pd.Timedelta(days=4)
        d = pd.DataFrame({"kickoff_utc":start + pd.to_timedelta([-30,-3,0,21,25,25,96],unit="h"),
                          "match_id":range(7),"league_id":1,"home_team_id":1,"away_team_id":2})
        d["availability_time"]=d.kickoff_utc+pd.Timedelta(hours=3)
        for t in TARGETS:
            d[t]=1
        cols=default_gbdt_feature_columns()
        base=build_point_in_time_features(d).set_index("match_id")[cols]
        for mode in ("delay24","freeze"):
            x=shifted(d,start,end,mode)
            self.assertEqual(x.availability_time.iloc[0],d.availability_time.iloc[0])
            self.assertEqual(len(x),6)
            actual=rebuild_base(x,base,start)
            expected=build_point_in_time_features(x).set_index("match_id")[cols]
            pd.testing.assert_frame_equal(actual[cols],expected,check_dtype=False)
            self.assertEqual(actual.loc[3,"home_history_matches"],1)
            self.assertEqual(actual.loc[4,"home_history_matches"],3 if mode=="delay24" else 1)
