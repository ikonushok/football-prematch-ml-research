import unittest

import numpy as np

from src.research_diagnostics import calibration, paired_block_bootstrap


class TestResearchDiagnostics(unittest.TestCase):
    def test_bias_and_constant_prediction(self):
        result = calibration([1, 3], [3, 3])
        self.assertEqual(result["bias_prediction_minus_y"], 1)
        self.assertIsNone(result["calibration_slope_ols"])

    def test_paired_identical(self):
        result = paired_block_bootstrap([1, 2, np.nan], [1, 3, 4], [1, 3, 4],
                                        ["2025-01-01", "2025-01-09", "2025-01-10"])
        self.assertEqual(result["n"], 2)
        self.assertEqual(result["ci95"], [0, 0])

    def test_macro_bootstrap_identical_predictions(self):
        import pandas as pd
        from src.feature_state import TARGETS
        from src.research_diagnostics import paired_macro_bootstrap
        frame = pd.DataFrame({"kickoff_utc": pd.to_datetime(["2025-03-01", "2025-03-10"])})
        for target in TARGETS:
            frame[target] = [1., 3.]
            frame[f"base__{target}"] = [2., 2.]
            frame[f"candidate__{target}"] = [2., 2.]
        result = paired_macro_bootstrap([frame], base="base", candidate="candidate", draws=20)
        self.assertEqual(result["score"], 1.)
        self.assertEqual(result["ci95"], [1., 1.])
