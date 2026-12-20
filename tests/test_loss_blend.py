import unittest

import numpy as np
import pandas as pd

from src.loss_blend import TARGETS, forecast, mix, select_weights


class LossBlendTest(unittest.TestCase):
    def test_family_selection_and_ties(self):
        truth = pd.DataFrame(np.ones((6,4)), columns=TARGETS)
        mean = truth + 1
        median = mean.copy()
        median.iloc[:, :2] = 1.
        weights, _ = select_weights(truth, mean, median, [1., .5, 0.])
        self.assertEqual(weights, {"goals": 1., "corners": 0.})
        pd.testing.assert_frame_equal(mix(mean, median, weights), median)
        with self.assertRaises(ValueError):
            mix(mean, median.iloc[::-1], weights)

    def test_strict_training_and_floor(self):
        h = pd.DataFrame(np.zeros((8,4)), columns=TARGETS)
        h["availability_time"] = pd.date_range("2025-01-01", periods=8)
        h.loc[4:, list(TARGETS)] = 99
        x = pd.DataFrame({"x":range(8)})
        inputs = dict(goals=x, corners=x)
        def run(idx):
            return forecast(inputs, h, h.availability_time.iloc[4], idx,
                            dict(max_iter=2, min_samples_leaf=1, random_state=42), "absolute_error")
        np.testing.assert_allclose(run(h.index[5:]), 1e-6)
        with self.assertRaises(ValueError):
            run(h.index[3:])
