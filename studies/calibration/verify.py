"""Is the rescaled Student-t likelihood a real improvement, and can the rest of the gap be closed?

    python studies/calibration/verify.py

heavy_tails.py found that rescaling each PC so its standardised residuals have unit variance, and swapping the
Gaussian likelihood for a Student-t, improves MAE, coverage and CRPS together (spatial prior: 825.8 -> 782.2,
77.8 -> 80.3, 613.2 -> 572.4) while widening intervals by only 4%. Two things remain to check.

1. Significance. The expansion study showed a 6-year MAE change that looked like a gain and was not, so the
   44-year change here is tested the same way: paired on the same genomes, bootstrapped over sites rather
   than genomes, since errors are correlated within a site.

2. The remaining gap. Coverage is 80.3% against a nominal 90%, and it degrades with level (cov50 47.3,
   cov80 71.0, cov90 80.3), which is what is left of the tail. The degrees of freedom in heavy_tails.py are
   fitted by maximum likelihood on residuals at the true date; that describes the field's error distribution
   but is not the same as making the *posterior over dates* calibrated. So this also fits nu out of fold by
   held-out log score, the way the report already fits its temperature, which targets calibration directly.

Writes results/studies/calibration/verify.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "studies" / "calibration"))
from correlated_pcs import build_arrays  # noqa: E402
from heavy_tails import ll_base, ll_t, nu_fit, scale_fit, with_temp  # noqa: E402

from gpbayes.evaluate import no_fit, run_variants  # noqa: E402
from gpbayes.paths import RESULTS_DIR  # noqa: E402
from gpbayes.posterior import log_score, posterior  # noqa: E402
from gpbayes.splits import site_groups  # noqa: E402
from gpbayes.data import load_dataset  # noqa: E402

OUT = RESULTS_DIR / "studies" / "calibration"
BOOT = 4000
RNG = np.random.default_rng(20261219)
NU_BOUNDS = (2.1, 60.0)


def fit_scaled_t_logscore(prior):
    """Per-PC scale as before, but nu chosen to calibrate the posterior, not to fit the residuals."""
    def f(Ao):
        c = scale_fit(Ao)["c"]
        lp = Ao["lp"] if prior == "spatial" else None

        def nll(nu):
            return log_score(posterior(ll_t(Ao, {"c": c, "nu": nu}), lp), Ao["date"])

        nu = float(minimize_scalar(nll, bounds=NU_BOUNDS, method="bounded").x)
        return {"c": c, "nu": nu}
    return f


def paired(y, a, b, site):
    ea, eb = np.abs(y - a), np.abs(y - b)
    diff = ea - eb
    groups = [np.asarray(v) for v in pd.Series(site).groupby(site).indices.values()]
    deltas = np.empty(BOOT)
    for i in range(BOOT):
        pick = RNG.integers(0, len(groups), len(groups))
        deltas[i] = diff[np.concatenate([groups[j] for j in pick])].mean()
    return dict(mae_delta=float(diff.mean()), ci_lo=float(np.percentile(deltas, 2.5)),
                ci_hi=float(np.percentile(deltas, 97.5)),
                wilcoxon_p=float(wilcoxon(ea, eb).pvalue), better_frac=float((diff < 0).mean()))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    A = build_arrays()
    prior = "spatial"
    V = {
        "base (report)": (no_fit, ll_base),
        "rescaled + student-t": (lambda Ao: {"c": scale_fit(Ao)["c"], "nu": nu_fit(Ao, scale_fit(Ao)["c"])}, ll_t),
        "rescaled + student-t (nu by log score)": (fit_scaled_t_logscore(prior), ll_t),
    }
    tab, per, params = run_variants(A, V, "site", priors=(prior,))
    pd.set_option("display.width", 230)
    print(tab.round(1).to_string(index=False))
    for name in V:
        nus = [p.get("nu") for p in params[(name, prior)].values() if "nu" in p]
        if nus:
            print(f"  {name}: nu per fold {np.round(nus, 1)}")

    # sites, for a bootstrap that respects within-site correlation
    d = load_dataset().query("set == 'direct'").reset_index(drop=True)
    site = pd.Series(site_groups(d), index=d.gid).reindex(A["gid"]).to_numpy()
    y = A["date"]
    print(f"\npaired against the report, bootstrap over {pd.Series(site).nunique():,} sites; negative = better:")
    rows = []
    base = per[f"base (report)|{prior}|med"].to_numpy()
    for name in list(V)[1:]:
        s = paired(y, per[f"{name}|{prior}|med"].to_numpy(), base, site)
        rows.append(dict(variant=name, **s))
        verdict = "SIGNIFICANT" if s["ci_hi"] < 0 else "not significant"
        print(f"  {name}\n    MAE {s['mae_delta']:+.1f} y  95% CI [{s['ci_lo']:+.1f}, {s['ci_hi']:+.1f}]"
              f"  Wilcoxon p={s['wilcoxon_p']:.3g}  better on {100*s['better_frac']:.1f}% -> {verdict}")
    tab.merge(pd.DataFrame(rows), left_on="variant", right_on="variant", how="left") \
       .to_csv(OUT / "verify.csv", index=False)


if __name__ == "__main__":
    main()
