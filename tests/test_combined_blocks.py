import unittest
import pandas as pd
from src.combined_blocks import design


class CombinedBlocksTest(unittest.TestCase):
    def test_delayed_statistics_only(self):
        groups = {k: pd.DataFrame({k: [1, 2]}, index=[2, 1])
                  for k in ("B", "P", "S", "D", "C", "P24", "S24")}
        groups["S24"] = groups["S24"].sort_index()
        x = design(groups, "BPSDC24")
        self.assertEqual(list(x), ["B", "P24", "S24", "D", "C"])
        self.assertEqual(x.loc[2, "S24"], 1)
        self.assertEqual(list(design(groups, "BDC")), ["B", "D", "C"])
        self.assertEqual(list(design(groups, "BPDC")), ["B", "P", "D", "C"])
