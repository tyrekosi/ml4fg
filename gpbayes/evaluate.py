"""Cross-fitted evaluation of GP-Bayes variants on saved field predictions."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BLOCK_WINDOW_BP, GRID
from .paths import VALIDATION_DIR
from .posterior import central_coverage, posterior, summarize


def load_arrays(split):
    A = dict(np.load(VALIDATION_DIR / f"arrays_{split}.npz", allow_pickle=True))
    return add_true_residuals(A)


def add_true_residuals(A):
    gi = np.clip(np.searchsorted(GRID, A["date"]), 0, len(GRID) - 1)
    i = np.arange(len(gi))
    A["z_true"] = (A["y"] - A["mu"][i, gi]) / A["sd"][i, gi]
    return A


def subset(A, mask):
    n = len(A["date"])
    return {k: (v[mask] if isinstance(v, np.ndarray) and v.ndim and len(v) == n else v) for k, v in A.items()}


def block_fit_source(site_A):
    lo, hi = BLOCK_WINDOW_BP
    return subset(site_A, ~((site_A["date"] >= lo) & (site_A["date"] <= hi)))


def no_fit(_):
    return {}


def cross_fit(A, fit, loglik, prior, fit_on=None):
    y = A["date"]
    out = {k: np.empty(len(y)) for k in ("med", "lo", "hi", "pit", "crps")}
    T = np.ones(len(y))
    params = {}
    for k in np.unique(A["fold"]):
        te = A["fold"] == k
        p = fit(fit_on if fit_on is not None else subset(A, ~te))
        params[int(k)] = p
        At = subset(A, te)
        P = posterior(loglik(At, p), At["lp"] if prior == "spatial" else None, p.get("T", 1.0))
        s = summarize(P, y[te])
        for key in out:
            out[key][te] = s[key]
        T[te] = p.get("T", 1.0)
    out["T"] = T
    return out, params


def score(out, y):
    e = np.abs(out["med"] - y)
    return dict(
        MAE=float(e.mean()),
        within500=float(100.0 * (e <= 500.0).mean()),
        cov50=central_coverage(out["pit"], 0.5),
        cov80=central_coverage(out["pit"], 0.8),
        cov90=float(100.0 * ((y >= out["lo"]) & (y <= out["hi"])).mean()),
        width90=float((out["hi"] - out["lo"]).mean()),
        CRPS=float(out["crps"].mean()),
    )


def run_variants(A, variants, split, label="variant", fit_on=None, priors=("flat", "spatial")):
    rows, per, allp = [], {"gid": A["gid"], "date": A["date"]}, {}
    for name, (fit, ll) in variants.items():
        for prior in priors:
            out, params = cross_fit(A, fit, ll, prior, fit_on)
            rows.append(dict(split=split, **{label: name}, prior=prior, T=float(np.median(out["T"])), **score(out, A["date"])))
            for key in ("med", "lo", "hi", "pit"):
                per[f"{name}|{prior}|{key}"] = out[key]
            allp[(name, prior)] = params
    return pd.DataFrame(rows), pd.DataFrame(per), allp
