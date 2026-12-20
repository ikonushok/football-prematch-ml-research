import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.family_benchmark import benchmark, TARGETS


class FamilyBenchmarkTest(unittest.TestCase):
    def test_training_mask_and_imputation(self):
        data = pd.DataFrame({"value": [1., 3., 500., np.nan, 900.]})
        train = pd.DataFrame(1., index=range(4), columns=TARGETS)
        train.loc[2, TARGETS[0]] = np.nan
        inputs = dict(goals=data, corners=data)
        with patch("src.family_benchmark.fit_family", return_value=None) as fit, \
                patch("src.family_benchmark.predict_family", return_value=np.ones(1)):
            pred, cost = benchmark("hist", inputs, train, data.index[-1:])
        np.testing.assert_array_equal(fit.call_args_list[0].args[1].ravel(), [1.,3.,2.])
        self.assertEqual(fit.call_args_list[1].args[1][-1,0], 3.)
        self.assertEqual(tuple(pred.columns), TARGETS)
        self.assertGreater(cost["peak_rss_mib"], 0)
        with self.assertRaises(ValueError):
            benchmark("hist", inputs, train, data.index[:1])
