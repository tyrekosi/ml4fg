"""Tests for Bayesian inversion math, posterior summaries, and calibration metrics."""
import unittest
import numpy as np

from gpbayes.config import GRID
from gpbayes.likelihoods import gaussian
from gpbayes.posterior import metrics, posterior, summarize


class TestPosterior(unittest.TestCase):
    def test_posterior_normalizes_and_shifts_with_prior(self):
        rng = np.random.default_rng(42)
        ll = rng.normal(0.0, 2.0, size=(5, len(GRID)))
        P_flat = posterior(ll)
        np.testing.assert_allclose(P_flat.sum(axis=1), 1.0, atol=1e-12)
        self.assertTrue(np.all(P_flat >= 0.0))

        # Strong prior concentrated near 3,000 BP must pull median near 3,000 BP
        lp = -0.5 * ((GRID - 3000.0) / 100.0) ** 2
        P_prior = posterior(np.zeros((2, len(GRID))), logprior=np.vstack([lp, lp]))
        s = summarize(P_prior, np.array([3000.0, 3000.0]))
        np.testing.assert_allclose(s["med"], 3000.0, atol=50.0)
        self.assertTrue(np.all(s["lo"] < s["med"]))
        self.assertTrue(np.all(s["med"] < s["hi"]))

    def test_gaussian_inversion_recovers_exact_date(self):
        # Synthetic 5-PC linear trajectory over time
        mu = np.stack([(GRID / 2000.0) * (k + 1) for k in range(5)], axis=-1)[None, :, :]
        sd = np.full_like(mu, 0.25)
        true_t = 4250.0
        y = np.array([[(true_t / 2000.0) * (k + 1) for k in range(5)]])
        ll = gaussian(y, mu, sd)
        P = posterior(ll)
        s = summarize(P, np.array([true_t]))
        self.assertAlmostEqual(float(s["med"][0]), true_t, delta=50.0)
        m = metrics(np.array([true_t]), s["med"], s)
        self.assertEqual(m["cov90"], 100.0)
        self.assertLess(m["CRPS"], 50.0)


if __name__ == "__main__":
    unittest.main()
