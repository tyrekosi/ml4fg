"""Likelihood p(ancestry | location, t) from the GP field's predicted mean and SD."""
from __future__ import annotations

import numpy as np


def standardize(y, mu, sd):
    return (y[:, None, :] - mu) / sd


def gaussian(y, mu, sd, pcs=None, extra_var=None):
    """Independent Gaussians over PCs (naive Bayes; the report's likelihood)."""
    var = sd ** 2
    if extra_var is not None:
        var = np.maximum(var + extra_var[:, None, :], 0.25 * var)
    ll = -0.5 * (y[:, None, :] - mu) ** 2 / var - 0.5 * np.log(var)
    return (ll if pcs is None else ll[:, :, list(pcs)]).sum(-1)
