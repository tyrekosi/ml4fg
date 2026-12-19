"""Posterior over the date grid, summaries (median, 90% interval, PIT, CRPS), and evaluation metrics."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

from .config import GRID


def posterior(ll, logprior=None, T=1.0):
    """Normalize log-likelihood (+ optional log prior) into a discrete posterior over the date grid."""
    z = ll / T if T != 1.0 else ll
    if logprior is not None:
        z = z + logprior
    z = z - z.max(1, keepdims=True)
    P = np.exp(z)
    return P / P.sum(1, keepdims=True)


def summarize(P, y, grid=GRID):
    """Median (point estimate), 5%/95% quantiles (90% interval), PIT, and CRPS."""
    cdf = np.cumsum(P, 1)
    q = lambda a: grid[np.argmax(cdf >= a, 1)]
    med, lo, hi = q(0.5), q(0.05), q(0.95)
    crps = (((cdf - (grid[None] >= y[:, None])) ** 2) * (grid[1] - grid[0])).sum(1)
    pit = cdf[np.arange(len(y)), np.clip(np.searchsorted(grid, y), 0, len(grid) - 1)]
    return dict(pred=med, med=med, lo=lo, hi=hi, crps=crps, pit=pit)


def metrics(y, p, extra=None):
    """Point-estimate errors, plus interval coverage and CRPS when extra is provided."""
    e = np.abs(y - p)
    out = dict(
        MAE=float(e.mean()),
        MedAE=float(np.median(e)),
        RMSE=float(np.sqrt((e ** 2).mean())),
        within500=float(100.0 * (e <= 500.0).mean()),
        over1000=float(100.0 * (e > 1000.0).mean()),
    )
    if extra is not None:
        out.update(
            cov90=float(100.0 * ((y >= extra["lo"]) & (y <= extra["hi"])).mean()),
            width90=float((extra["hi"] - extra["lo"]).mean()),
            CRPS=float(extra["crps"].mean()),
        )
    return out


def central_coverage(pit, level):
    a = (1.0 - level) / 2.0
    return float(100.0 * ((pit >= a) & (pit <= 1.0 - a)).mean())


def log_score(P, y, grid=GRID):
    idx = np.clip(np.searchsorted(grid, y), 0, len(grid) - 1)
    return float(-np.log(P[np.arange(len(y)), idx] + 1e-12).mean())


def fit_temperature(ll, logprior, y, bounds=(0.5, 8.0)):
    r = minimize_scalar(lambda t: log_score(posterior(ll, logprior, t), y), bounds=bounds, method="bounded")
    return float(r.x)
