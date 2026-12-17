import unittest
import numpy as np
from scipy.stats import poisson, nbinom
from src.count_distributions import (poisson_logpmf, nb_logpmf, bivariate_logpmf,
                                     beta_binomial_logpmf, fit_count_glm)


class DistributionTest(unittest.TestCase):
    def test_pmf_limits(self):
        y = np.array([0., 1., 5., 10.])
        mu = np.array([1., 2., 4., 7.])
        np.testing.assert_allclose(poisson_logpmf(y, mu), poisson.logpmf(y, mu))
        np.testing.assert_allclose(nb_logpmf(y, mu, .2), nbinom.logpmf(y, 5, 5/(5+mu)))
        np.testing.assert_allclose(nb_logpmf(y, mu, 1e-6), poisson_logpmf(y, mu), atol=1e-4)

    def test_joint_independence(self):
        y = np.array([[0., 2.], [3., 1.], [5., 4.]])
        mu = np.array([[2., 3.], [4., 2.], [5., 6.]])
        np.testing.assert_allclose(bivariate_logpmf(y, mu, 0), poisson_logpmf(y, mu).sum(axis=1))
        self.assertTrue(np.isfinite(beta_binomial_logpmf(y, mu, 10)).all())

    def test_glm(self):
        x = np.ones((100, 1))
        y = np.tile([2., 4.], 50)
        for alpha in (0, .2):
            beta = fit_count_glm(x, y, alpha=alpha)
            self.assertAlmostEqual(np.exp(beta[0]), 3., places=4)
