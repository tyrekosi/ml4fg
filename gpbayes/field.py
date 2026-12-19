"""The ancestry field: an anisotropic Gaussian process over (latitude, longitude, time) for PC1-5."""
from __future__ import annotations

import time
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as C, RBF, WhiteKernel

from .config import GP_FEATS, GRID, KERNEL_SEED, KERNEL_SUBSAMPLE, PRIOR_BW_KM, PRIOR_BW_T, SCALE
from .priors import spatial_log_prior


def learn_kernel(d, feats=GP_FEATS, n_sub=KERNEL_SUBSAMPLE, verbose=True):
    sub = d.sample(min(n_sub, len(d)), random_state=KERNEL_SEED)
    k = C(1.0) * RBF([1.0, 1.0, 1.0], (1e-2, 1e2)) + WhiteKernel(0.3, (1e-3, 10))
    gp = GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=1, random_state=KERNEL_SEED)
    t0 = time.time()
    gp.fit(sub[["lat", "lon", "date"]].values / SCALE, sub[list(feats)].values)
    if verbose:
        print(f"GP kernel learned in {time.time() - t0:.0f}s: {gp.kernel_}", flush=True)
    return gp.kernel_


def kernel_scales(kernel):
    """Learned length-scales in physical units (deg lat, deg lon, years) and white-noise level."""
    return kernel.k1.k2.length_scale * SCALE, kernel.k2.noise_level


class GPBayes:
    """Spatiotemporal GP ancestry field and Bayesian date inversion."""

    def __init__(self, kernel, feats=GP_FEATS):
        self.kernel = kernel
        self.feats = list(feats)

    def fit(self, d):
        X = d[["lat", "lon", "date"]].values / SCALE
        self.gp = GaussianProcessRegressor(self.kernel, normalize_y=True, optimizer=None)
        self.gp.fit(X, d[self.feats].values)
        self.tr = d[["lat", "lon", "date"]].values
        return self

    def predict_points(self, lat, lon, t, chunk=20_000):
        Q = np.column_stack([lat, lon, t]) / SCALE
        mus, sds = [], []
        for i in range(0, len(Q), chunk):
            m, s = self.gp.predict(Q[i:i + chunk], return_std=True)
            mus.append(m)
            sds.append(s)
        return np.concatenate(mus), np.concatenate(sds)

    def predict(self, d):
        n, G = len(d), len(GRID)
        mu, sd = self.predict_points(
            np.repeat(d.lat.values, G),
            np.repeat(d.lon.values, G),
            np.tile(GRID, n),
        )
        return mu.reshape(n, G, -1), sd.reshape(n, G, -1)

    def prior(self, lat, lon, bw_km=PRIOR_BW_KM, bw_t=PRIOR_BW_T):
        return spatial_log_prior(self.tr, lat, lon, GRID, bw_km, bw_t)

    def loglik(self, d):
        mu, sd = self.predict(d)
        y = d[self.feats].values[:, None, :]
        return (-0.5 * ((y - mu) / sd) ** 2 - np.log(sd)).sum(-1)

    def posterior(self, d, prior="flat"):
        ll = self.loglik(d)
        if prior == "spatial":
            ll = ll + np.stack([self.prior(a, b) for a, b in zip(d.lat, d.lon)])
        ll -= ll.max(1, keepdims=True)
        p = np.exp(ll)
        return p / p.sum(1, keepdims=True)
