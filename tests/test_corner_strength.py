import unittest
import numpy as np
import pandas as pd
from src.corner_strength import corner_residual_features


class CornerStrengthTest(unittest.TestCase):
    def test_strict_availability_and_missing(self):
        d = pd.DataFrame({"match_id": [1, 2, 3], "kickoff_utc": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03"]),
                          "availability_time": pd.to_datetime(["2025-01-02 00:00", "2025-01-02 03:00", "2025-01-03 03:00"]),
                          "home_team_id": [1, 1, 1], "away_team_id": [2, 3, 4],
                          "home_corners_90": [10, np.nan, 99], "away_corners_90": [4, 4, 99]})
        b = pd.DataFrame(index=pd.Index([1, 2, 3], name="match_id"))
        for side in ("home", "away"):
            for direction in ("for", "against"):
                b[f"{side}_ewma_corners_{direction}_90d"] = 5.
            b[f"{side}_corners_90_prior"] = 5.
        f = corner_residual_features(d, b)
        self.assertEqual(f.loc[2, "home_corner_adjusted_for"], 0)
        self.assertGreater(f.loc[3, "home_corner_adjusted_for"], 0)
        d.loc[2, "home_corners_90"] = 0
        pd.testing.assert_frame_equal(f, corner_residual_features(d, b))
