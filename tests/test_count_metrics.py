import unittest
import numpy as np
import pandas as pd
from src.count_metrics import TARGETS, count_metrics

class TestCountMetrics(unittest.TestCase):
    def setUp(self):
        self.y = pd.DataFrame([[1, 0, 2, np.nan], [2, 1, 4, 3]], index=[11, 12], columns=TARGETS)
        self.p = pd.DataFrame([[1, 0, 2, 1], [1, 2, 4, 3]], index=[11, 12], columns=TARGETS)
    def test_fixed_masks_and_totals(self):
        r = count_metrics(self.y, self.p.iloc[::-1])
        self.assertEqual(len(r), 10)
        self.assertEqual(r['MAE_total_goals']['value'], 0)
        self.assertEqual(r['MAE_total_corners']['n'], 1)
        self.assertEqual(r['deviance_away_goals_90']['clipped_n'], 1)
    def test_missing_and_invalid_predictions(self):
        with self.assertRaises(ValueError): count_metrics(self.y, self.p.iloc[:1])
        self.p.loc[11, 'away_corners_90'] = np.nan
        with self.assertRaises(ValueError): count_metrics(self.y, self.p)

if __name__ == '__main__': unittest.main()
