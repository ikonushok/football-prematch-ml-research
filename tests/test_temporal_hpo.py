import unittest
import pandas as pd
from src.temporal_hpo import inner_windows,metric_ratio


class TemporalHpoTest(unittest.TestCase):
    def test_windows(self):
        w=inner_windows("2025-03-01")
        self.assertEqual(w[0][0],pd.Timestamp("2024-12-01"))
        self.assertEqual(w[-1][1],pd.Timestamp("2025-03-01"))
        self.assertTrue(all(w[i][1]==w[i+1][0] for i in range(2)))

    def test_ratio_masks(self):
        a={"m":{"value":2.,"ids_sha256":"a"}}
        b={"m":{"value":4.,"ids_sha256":"a"}}
        self.assertEqual(metric_ratio(a,b),.5)
        b["m"]["ids_sha256"]="b"
        with self.assertRaises(ValueError): metric_ratio(a,b)
