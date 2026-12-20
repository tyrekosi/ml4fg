"""The posterior is overconfident because the PCs are not independent. Analysis only.

    python studies/calibration/correlated_pcs.py

The report's likelihood (gpbayes/likelihoods.py) is "independent Gaussians over PCs (naive Bayes)": it sums
five per-PC log-densities as if the five were five separate observations. They are not. When the field is
wrong at some place and time it is wrong in all five PCs together, so the evidence is counted several times
over and the posterior comes out too sharp. The report measures the symptom -- nominal 90% intervals hold the
truth 77.8% of the time on the site split -- and pipeline/06 already offers a cure, a single temperature
fitted out of fold. It works (90.2% coverage) but costs 74 years of MAE and makes intervals 71% wider,
which is why the report does not use it.

The fitted temperature is the clue: T = 4.5 against K = 5 PCs. That is almost exactly "five observations are
really about one". A scalar temperature fixes this by diluting *all* the evidence equally. Modelling the
correlation instead should remove the double counting while keeping the information that is genuinely there.

So this adds a multivariate-normal likelihood using the residual correlation matrix R between PCs, estimated
out of fold from training residuals at the true date, with the GP's own per-PC sd kept as the scale:

    z = (y - mu) / sd ;  loglik = -0.5 z' R^-1 z - 0.5 log|R| - sum log sd

R = I recovers the report's likelihood exactly, so the comparison is like for like. Variants are cross-fitted
with the report's own machinery (gpbayes.evaluate.run_variants), so calibration parameters are never fitted on
the fold they are scored on.

Writes results/studies/calibration/variants_site.csv and pc_correlation.csv.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from gpbayes import GPBayes, GP_FEATS, SCALE, learn_kernel  # noqa: E402
from gpbayes.data import load_dataset  # noqa: E402
from gpbayes.evaluate import add_true_residuals, no_fit, run_variants  # noqa: E402
from gpbayes.likelihoods import gaussian  # noqa: E402
from gpbayes.paths import RESULTS_DIR  # noqa: E402
from gpbayes.posterior import fit_temperature  # noqa: E402
from gpbayes.splits import attach_folds, site_splits, study_splits  # noqa: E402

OUT = RESULTS_DIR / "studies" / "calibration"

K = len(GP_FEATS)
SHRINK = 0.05          # pull R a little towards I so it stays invertible on small folds


def coverage_noise_slope(gpb, tr):
    r2 = (tr[GP_FEATS].values - gpb.gp.predict(tr[["lat", "lon", "date"]].values / SCALE)) ** 2
    A = np.column_stack([np.ones(len(tr)), 1.0 / tr.snps.values])
    return np.array([max(0.0, np.linalg.lstsq(A, r2[:, k], rcond=None)[0][1]) for k in range(K)])


def build_arrays(split: str = "site"):
    """Same per-fold GP predictions pipeline/06 saves, regenerated here so this study stands alone."""
    cache = OUT / f"arrays_{split}.npz"
    if cache.exists():
        return add_true_residuals(dict(np.load(cache, allow_pickle=True)))
    d = attach_folds(load_dataset().query("set == 'direct'").reset_index(drop=True))
    folds = {"site": site_splits, "study": study_splits}[split]
    parts = []
    for k, (tr, te) in enumerate(folds(d)):
        t0 = time.time()
        gpb = GPBayes(learn_kernel(tr)).fit(tr)
        mu, sd = gpb.predict(te)
        lp = np.stack([gpb.prior(a, b) for a, b in zip(te.lat, te.lon)]).astype(np.float32)
        b = coverage_noise_slope(gpb, tr)
        parts.append(dict(mu=mu.astype(np.float32), sd=sd.astype(np.float32), lp=lp,
                          y=te[GP_FEATS].values.astype(np.float32), date=te.date.values,
                          snps=te.snps.values, gid=te.gid.values, fold=np.full(len(te), k),
                          b=np.repeat(b[None], len(te), 0),
                          inv=np.full(len(te), float(np.mean(1.0 / tr.snps.values)))))
        print(f"  fold {k}: n_test={len(te)} ({time.time() - t0:.0f}s)", flush=True)
    A = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **A)
    return add_true_residuals(A)


def corr_from(Ao):
    R = np.corrcoef(Ao["z_true"], rowvar=False)
    return (1.0 - SHRINK) * R + SHRINK * np.eye(K)


def mvn_fit(Ao):
    R = corr_from(Ao)
    return {"Rinv": np.linalg.inv(R), "logdetR": float(np.linalg.slogdet(R)[1])}


def ll_mvn(A, p):
    if "Rinv" not in p:
        return gaussian(A["y"], A["mu"], A["sd"])
    z = (A["y"][:, None, :] - A["mu"]) / A["sd"]
    quad = np.einsum("ngk,kl,ngl->ng", z, p["Rinv"], z, optimize=True)
    return -0.5 * quad - 0.5 * p["logdetR"] - np.log(A["sd"]).sum(-1)


def ll_base(A, _):
    return gaussian(A["y"], A["mu"], A["sd"])


def with_temp(fit, ll, prior):
    def f(Ao):
        p = fit(Ao)
        p["T"] = fit_temperature(ll(Ao, p), Ao["lp"] if prior == "spatial" else None, Ao["date"])
        return p
    return f


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    A = build_arrays()

    R = corr_from(A)
    pd.DataFrame(R, index=GP_FEATS, columns=GP_FEATS).round(3).to_csv(OUT / "pc_correlation.csv")
    ev = np.linalg.eigvalsh(R)[::-1]
    print("\nresidual correlation between PCs (all folds pooled):")
    print(pd.DataFrame(R, index=GP_FEATS, columns=GP_FEATS).round(2).to_string())
    print(f"\neigenvalues {np.round(ev, 2)}")
    print(f"effective independent PCs (sum(ev)^2 / sum(ev^2)): {ev.sum() ** 2 / (ev ** 2).sum():.2f} of {K}")

    tables = []
    for prior in ("flat", "spatial"):
        V = {
            "base (report)": (no_fit, ll_base),
            "base+temp": (with_temp(no_fit, ll_base, prior), ll_base),
            "correlated PCs": (mvn_fit, ll_mvn),
            "correlated PCs+temp": (with_temp(mvn_fit, ll_mvn, prior), ll_mvn),
        }
        t, _, _ = run_variants(A, V, "site", priors=(prior,))
        tables.append(t)
    out = pd.concat(tables, ignore_index=True)
    out.to_csv(OUT / "variants_site.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n" + out.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
