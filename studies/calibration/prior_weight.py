"""The rest of the overconfidence is in the prior, not the likelihood. Analysis only.

    python studies/calibration/prior_weight.py      (after correlated_pcs.py, which caches the arrays)

heavy_tails.py left coverage at 80.3% against a nominal 90%. The same table says where the rest of it is:
with the rescaled Student-t likelihood held fixed, the *flat* prior gives 85.1% coverage and the spatial
prior 80.3%. The spatial prior buys 30 years of MAE (812.7 -> 782.2) and costs nearly five points of
coverage, so it is contributing more confidence than it has earned.

That is not surprising. spatial_log_prior is a kernel density over training dates with fixed bandwidths
(PRIOR_BW_KM, PRIOR_BW_T) and a uniform floor; nothing about it is fitted, so there is no reason its
sharpness should be right. The expansion study already showed this prior is a bigger lever on the model
than it looks -- swapping which genomes build it moved MAE by 30 years.

So rather than keeping it whole or dropping it, this fits how far to trust it:

    posterior  ∝  likelihood  x  prior ** w,    w fitted out of fold by held-out log score

w = 1 is the report, w = 0 is the flat prior, and the data picks what lies between. Because
gpbayes.evaluate.cross_fit passes the prior in itself, w is applied by folding w * lp into the likelihood
and running the variant with prior="flat"; the arithmetic is identical.

Also tests the report's heteroscedastic term (pipeline/06's `hetero`, a per-genome variance from SNP count)
combined with the Student-t, which has not been tried: alone it does not help, but alone it was also being
asked to fix a heavy tail with a Gaussian.

Writes results/studies/calibration/prior_weight.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "studies" / "calibration"))
from correlated_pcs import build_arrays  # noqa: E402
from heavy_tails import nu_fit, scale_fit, student_t  # noqa: E402

from gpbayes.evaluate import run_variants  # noqa: E402
from gpbayes.likelihoods import gaussian  # noqa: E402
from gpbayes.paths import RESULTS_DIR  # noqa: E402
from gpbayes.posterior import log_score, posterior  # noqa: E402

OUT = RESULTS_DIR / "studies" / "calibration"
W_BOUNDS = (0.0, 1.5)


def hetero_var(A):
    """pipeline/06's heteroscedastic term: extra variance from this genome's SNP count."""
    return A["b"] * (1.0 / A["snps"] - A["inv"])[:, None]


def core(A, p):
    """Likelihood only, before the prior: rescaled Student-t, optionally with the SNP-count term."""
    sd = A["sd"]
    if p.get("hetero"):
        sd = np.sqrt(np.maximum(sd ** 2 + hetero_var(A)[:, None, :], 0.25 * sd ** 2))
    if p.get("nu") is None:
        return gaussian(A["y"], A["mu"], sd * p.get("c", 1.0))
    return student_t(A["y"], A["mu"], sd, p["nu"], p.get("c"))


def ll_weighted(A, p):
    """Fold w * log prior into the likelihood so cross_fit can be run with prior='flat'."""
    return core(A, p) + p.get("w", 1.0) * A["lp"]


def make_fit(student=True, hetero=False, fit_w=True):
    def f(Ao):
        p = {"hetero": hetero}
        if student:
            p["c"] = scale_fit(Ao)["c"]
            p["nu"] = nu_fit(Ao, p["c"])
        else:
            p["c"] = np.ones(Ao["z_true"].shape[1])
            p["nu"] = None
        base = core(Ao, p)
        if fit_w:
            p["w"] = float(minimize_scalar(
                lambda w: log_score(posterior(base + w * Ao["lp"], None), Ao["date"]),
                bounds=W_BOUNDS, method="bounded").x)
        return p
    return f


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for split in ("site", "study"):
        A = build_arrays(split)
        V = {
            "base (report)": (make_fit(False, False, False), ll_weighted),
            "rescaled + student-t": (make_fit(True, False, False), ll_weighted),
            "rescaled + student-t, fitted prior weight": (make_fit(True, False, True), ll_weighted),
            "+ SNP-count variance, fitted prior weight": (make_fit(True, True, True), ll_weighted),
        }
        t, _, params = run_variants(A, V, split, priors=("flat",))
        t["prior"] = "spatial, weighted"
        for name in V:
            ws = [p.get("w") for p in params[(name, "flat")].values() if p.get("w") is not None]
            t.loc[t.variant == name, "w"] = np.median(ws) if ws else 1.0
        rows.append(t)
        for name in V:
            ws = [p.get("w") for p in params[(name, "flat")].values() if p.get("w") is not None]
            if ws:
                print(f"  {split} / {name}: w per fold {np.round(ws, 2)}")
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(OUT / "prior_weight.csv", index=False)
    pd.set_option("display.width", 240)
    print("\n" + out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
