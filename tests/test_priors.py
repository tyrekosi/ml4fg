"""Tests for flat and spatial priors."""
import unittest
import numpy as np

from gpbayes.config import GRID
from gpbayes.priors import flat_log_prior, spatial_log_prior


class TestPriors(unittest.TestCase):
    def test_flat_prior_is_uniform(self):
        lp = flat_log_prior(GRID)
        p = np.exp(lp)
        np.testing.assert_allclose(p.sum(), 1.0, atol=1e-12)
        np.testing.assert_allclose(p, 1.0 / len(GRID), atol=1e-12)

    def test_spatial_prior_normalizes_and_respects_floor(self):
        train = np.array([
            [51.5, -0.1, 4000.0],
            [51.6, -0.2, 4100.0],
            [40.0, 30.0, 8000.0],
        ])
        lp = spatial_log_prior(train, 51.5, -0.1, GRID, bw_km=500.0, bw_t=250.0, floor=0.05)
        p = np.exp(lp)
        np.testing.assert_allclose(p.sum(), 1.0, atol=1e-12)
        self.assertGreaterEqual(float(p.min()), 0.05 / len(GRID) - 1e-12)
        # Peak should be near 4,050 BP (London cluster), not 8,000 BP (Anatolia)
        peak_t = float(GRID[np.argmax(p)])
        self.assertLess(abs(peak_t - 4050.0), 150.0)


if __name__ == "__main__":
    unittest.main()
