import unittest
import numpy as np
import pandas as pd
from src.count_metrics import TARGETS
from src.domain_adaptation import core_fraction_weights, stable_sample, pooling_weights, population_shift


class TestDomainAdaptation(unittest.TestCase):
    def data(self):
        d = pd.DataFrame({"league_id": [1,1,2,2], "season_id": [3]*4,
                          "is_core_match": [True,False,True,False]})
        for t in TARGETS:
            d[t] = [1.,2.,3.,np.nan]
        return d

    def test_weights_and_pool(self):
        d = self.data()
        weights, audit = core_fraction_weights(d)
        for t in TARGETS:
            self.assertAlmostEqual(weights[t].mean(), 1)
            self.assertNotIn(3, weights[t].index)
            self.assertLessEqual(audit[t]["ess"], 3.00001)
        ev = pd.DataFrame({"league_id": [1,99]})
        p = pooling_weights(d[d.is_core_match], ev)
        self.assertTrue((p.iloc[1] == 0).all())
        self.assertEqual(population_shift(d)["core_n"], 2)

    def test_nested_sample(self):
        a = stable_sample(range(1000), .25)
        b = stable_sample(range(1000), .5)
        self.assertTrue(set(a).issubset(b))
        self.assertEqual(list(a), list(stable_sample(range(1000), .25)))

    def test_weighted_fit_rejects_missing_weights(self):
        from src.poisson_gbdt import fit_poisson_gbdt_models
        d = self.data()
        x = pd.DataFrame({"match_id": range(4), "x": [1.,2.,3.,4.]})
        y = d[list(TARGETS)]
        params = dict(learning_rate=.1, max_iter=2, max_leaf_nodes=3,
                      min_samples_leaf=2, l2_regularization=1.)
        with self.assertRaises(ValueError):
            fit_poisson_gbdt_models(x, y, feature_columns=["x"], sample_weights={}, **params)
        weights, _ = core_fraction_weights(d)
        models, _ = fit_poisson_gbdt_models(x, y, feature_columns=["x"], sample_weights=weights, **params)
        self.assertEqual(len(models), 4)
