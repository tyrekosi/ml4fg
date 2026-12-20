"""The posterior is not uniformly overconfident: it has a heavy tail. Analysis only.

    python studies/calibration/heavy_tails.py        (after correlated_pcs.py, which caches the arrays)

correlated_pcs.py ruled out the obvious explanation: the PC residuals are nearly independent (effectively
4.09 of 5), and a multivariate-normal likelihood does not improve calibration. The residuals themselves say
what is actually wrong. With z = (y - mu)/sd at the true date:

    PC1 0.98   PC2 1.13   PC3 0.87   PC4 0.93   PC5 2.66      (var(z); should be 1.0)
    chi2_5 per genome: mean 6.57 (expected 5.0) but median 2.46 (expected 4.35)

Two separate faults:

  PC5      its GP predictive sd is too small by a factor of 1.63, so it contributes far more evidence than
           it has earned. (The report's own pipeline/06 finds that simply dropping PC5 improves everything:
           MAE 825.8 -> 801.7, coverage 77.8 -> 80.4, CRPS 613 -> 591.)
  the tail the mean chi2 is above expectation while the median is well below it, so most genomes fit better
           than the model claims and a minority fit far worse. A Gaussian likelihood turns those few large
           residuals into astronomically small densities, which is what drags a single fitted temperature up
           to 4.5 -- and why that temperature costs 74 years of MAE: it widens the well-behaved majority to
           cover a badly-behaved few.

So instead of diluting all the evidence equally:

  rescaled   per-PC scale c_k fitted out of fold so that var(z_k / c_k) = 1
  student-t  a Student-t likelihood in place of the Gaussian, degrees of freedom fitted out of fold by
             maximum likelihood on training residuals; heavy tails bound how much one bad PC can say

Both are fitted out of fold with the report's own cross-fitting machinery. Gaussian with c = 1 and nu -> inf
recovers the report's likelihood exactly.

Writes results/studies/calibration/heavy_tails.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "studies" / "calibration"))
from correlated_pcs import build_arrays  # noqa: E402

from gpbayes import GP_FEATS  # noqa: E402
from gpbayes.evaluate import no_fit, run_variants  # noqa: E402
from gpbayes.likelihoods import gaussian  # noqa: E402
from gpbayes.paths import RESULTS_DIR  # noqa: E402
from gpbayes.posterior import fit_temperature  # noqa: E402

OUT = RESULTS_DIR / "studies" / "calibration"
K = len(GP_FEATS)
NU_BOUNDS = (2.1, 60.0)


def scale_fit(Ao):
    """Per-PC factor making the standardised residuals unit variance on the training folds."""
    return {"c": np.sqrt(Ao["z_true"].var(0)).astype(float)}


def nu_fit(Ao, c=None):
    """Degrees of freedom by maximum likelihood on the training residuals."""
    z = Ao["z_true"] / (c if c is not None else 1.0)
    z = z.ravel()

    def nll(nu):
        return -(gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi)
                 - (nu + 1) / 2 * np.log1p(z ** 2 / nu)).sum()

    return float(minimize_scalar(nll, bounds=NU_BOUNDS, method="bounded").x)


def student_t(y, mu, sd, nu, c=None):
    s = sd if c is None else sd * c
    z = (y[:, None, :] - mu) / s
    lp = (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi)
          - np.log(s) - (nu + 1) / 2 * np.log1p(z ** 2 / nu))
    return lp.sum(-1)


def ll_base(A, _):
    return gaussian(A["y"], A["mu"], A["sd"])


def ll_scaled(A, p):
    return gaussian(A["y"], A["mu"], A["sd"] * p["c"]) if "c" in p else ll_base(A, p)


def ll_t(A, p):
    return student_t(A["y"], A["mu"], A["sd"], p["nu"], p.get("c"))


def fit_scaled_t(Ao):
    c = scale_fit(Ao)["c"]
    return {"c": c, "nu": nu_fit(Ao, c)}


def with_temp(fit, ll, prior):
    def f(Ao):
        p = dict(fit(Ao))
        p["T"] = fit_temperature(ll(Ao, p), Ao["lp"] if prior == "spatial" else None, Ao["date"])
        return p
    return f


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    A = build_arrays()
    print("per-PC scale fitted on all folds:", np.round(np.sqrt(A["z_true"].var(0)), 2))
    print(f"degrees of freedom fitted on all folds: nu = {nu_fit(A):.1f}"
          f"   (rescaled first: {nu_fit(A, np.sqrt(A['z_true'].var(0))):.1f})\n")

    tables = []
    for prior in ("flat", "spatial"):
        V = {
            "base (report)": (no_fit, ll_base),
            "base+temp": (with_temp(no_fit, ll_base, prior), ll_base),
            "rescaled PCs": (scale_fit, ll_scaled),
            "student-t": (lambda Ao: {"nu": nu_fit(Ao)}, ll_t),
            "rescaled + student-t": (fit_scaled_t, ll_t),
            "rescaled + student-t + temp": (with_temp(fit_scaled_t, ll_t, prior), ll_t),
        }
        t, _, _ = run_variants(A, V, "site", priors=(prior,))
        tables.append(t)
    out = pd.concat(tables, ignore_index=True)
    out.to_csv(OUT / "heavy_tails.csv", index=False)
    pd.set_option("display.width", 230)
    print(out.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
