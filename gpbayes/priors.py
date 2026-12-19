"""Priors over date given location, p(t | x), evaluated on the date grid (log scale)."""
from __future__ import annotations

import numpy as np

from .config import PRIOR_BW_KM, PRIOR_BW_T, PRIOR_FLOOR


def flat_log_prior(grid):
    return np.full(len(grid), -np.log(len(grid)))


def spatial_log_prior(train, lat, lon, grid, bw_km=PRIOR_BW_KM, bw_t=PRIOR_BW_T, floor=PRIOR_FLOOR):
    """Density of training dates near (lat, lon) with Gaussian distance & time kernels and uniform floor."""
    dlat = np.radians(train[:, 0] - lat)
    dlon = np.radians(train[:, 1] - lon)
    a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(lat)) * np.cos(np.radians(train[:, 0])) * np.sin(dlon / 2) ** 2
    km = 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    w = np.exp(-0.5 * (km / bw_km) ** 2) + 1e-6
    p = (w[None] * np.exp(-0.5 * ((grid[:, None] - train[None, :, 2]) / bw_t) ** 2)).sum(1)
    p = p / p.sum() * (1.0 - floor) + floor / len(grid)
    return np.log(p)
