import unittest
import numpy as np
from src.learner_families import compact_columns, fit_family, predict_family


class FamilyTest(unittest.TestCase):
    def test_compact(self):
        cols = ["home_goals_for_mean", "home_venue_goals_for_mean", "home_ewma_goals_for_90d",
                "home_history_matches", "home_goals_90_prior", "elo_margin_home"]
        self.assertEqual(compact_columns(cols), [cols[i] for i in (0, 3, 4)])

    def test_glm(self):
        x = np.arange(60).reshape(30, 2) / 60
        p = predict_family(fit_family("poisson_glm", x, np.ones(30)*3), x)
        self.assertTrue(np.allclose(p, 3, atol=.01))

    def test_mirror_twice(self):
        import pandas as pd
        from src.learner_families import mirror_matrix
        cols = ["home_goals_for_mean", "away_goals_for_mean", "elo_margin_home",
                "elo_margin_away", "elo_margin_difference", "elo_margin_expected"]
        x = pd.DataFrame([[2., 3., 1500., 1600., -40., .4]], columns=cols)
        mirrored = pd.DataFrame(mirror_matrix(x, cols), columns=cols)
        np.testing.assert_allclose(mirror_matrix(mirrored, cols), x.to_numpy())

    def test_tweedie_mean(self):
        from src.learner_families import fit_tweedie
        x = np.zeros((50, 2))
        beta = fit_tweedie(x, np.full(50, 3.))
        self.assertAlmostEqual(np.exp(beta[0]), 3., places=4)
