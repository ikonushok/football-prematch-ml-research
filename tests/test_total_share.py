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

    def test_goal_predictions_use_requested_names(self):
        rng = np.random.default_rng(42)
        x = pd.DataFrame(rng.normal(size=(80, 3)))
        columns = ['home_goals_90', 'away_goals_90']
        y = pd.DataFrame(rng.poisson(1.5, size=(80, 2)), columns=columns)
        models = fit_total_share(x, y, dict(max_iter=2, min_samples_leaf=5, random_state=42), gbdt_only=True)
        result = predict_total_share(models, x, target_columns=columns)['total_share_gbdt']
        self.assertEqual(list(result.columns), columns)
        np.testing.assert_allclose(result.sum(axis=1), models[0].predict(x))
        self.assertTrue((result.to_numpy() >= 0).all())


class SeparateInputsTest(unittest.TestCase):
    def test_separate_design_and_alignment(self):
        x = pd.DataFrame({"pace": np.arange(40)})
        share = pd.DataFrame({"strength": np.arange(40), "pressure": np.ones(40)})
        y = pd.DataFrame({"home": np.arange(40) % 6, "away": np.arange(40) % 4})
        y.loc[1, "away"] = np.nan
        params = dict(max_iter=2, min_samples_leaf=2, random_state=42)
        with self.assertRaises(ValueError):
            fit_total_share(x, y, params, share_x=share.iloc[::-1])
        total, alloc = fit_total_share(x, y, params, share_x=share, gbdt_only=True)
        self.assertEqual(total.n_features_in_, 1)
        self.assertEqual(alloc.n_features_in_, 2)
        self.assertTrue((total.predict(x) > 0).all())
        np.testing.assert_allclose(alloc.predict_proba(share).sum(axis=1), 1)

    def test_volume_and_contrast(self):
        from src.total_share import corner_inputs
        x = {}
        for stat in ("shots","sot","bigc","poss","xg","corners"):
            for side, pair in (("home",(12,6)),("away",(4,8))):
                for direction, v in zip(("for","against"), pair):
                    key = (f"{side}_ewma_corners_{direction}_90d" if stat=="corners"
                           else f"stat_{stat}_{side}_{direction}")
                    x[key] = [v]
        style = pd.DataFrame({"home_feed1_bin0":[10], "home_home_share":[.55]})
        total, share = corner_inputs(pd.DataFrame(x), style)
        self.assertEqual(total.volume_shots.iloc[0], 15)
        self.assertEqual(share.advantage_corners.iloc[0], 5)
        self.assertNotIn("home_home_share", total)
        self.assertNotIn("home_feed1_bin0", share)
