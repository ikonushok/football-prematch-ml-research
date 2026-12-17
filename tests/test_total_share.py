import unittest
import numpy as np
import pandas as pd
from src.total_share import fit_total_share, predict_total_share, share_calibration


class TotalShareTest(unittest.TestCase):
    def test_coherence_and_missing(self):
        rng = np.random.default_rng(42)
        x = pd.DataFrame(rng.normal(size=(120, 3)))
        y = pd.DataFrame(rng.poisson(5, size=(120, 2)).astype(float),
                         columns=["home_corners_90", "away_corners_90"])
        y.iloc[0] = 0
        y.iloc[1, 0] = np.nan
        params = dict(learning_rate=.08, max_iter=3, max_leaf_nodes=5, min_samples_leaf=10,
                      l2_regularization=1., random_state=42)
        predictions = predict_total_share(fit_total_share(x, y, params), x)
        sums = [p.sum(axis=1).to_numpy() for p in predictions.values()]
        for p, total in zip(predictions.values(), sums):
            self.assertTrue((p.to_numpy() >= 0).all())
            np.testing.assert_allclose(total, sums[0])
            self.assertGreater(share_calibration(y, p)["n"], 0)

    def test_alignment(self):
        with self.assertRaises(ValueError):
            fit_total_share(pd.DataFrame([1]), pd.DataFrame([1, 2]), {})
