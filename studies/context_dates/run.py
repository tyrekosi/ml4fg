"""Evaluate adding 4,418 context-dated individuals to GP-Bayes training with 1 km site leakage control.

Outputs:
  results/studies/context_dates.csv
  results/studies/context_dates_bootstrap.csv
"""
from __future__ import annotations

import time
import numpy as np
import pandas as pd

from gpbayes import GPBayes, GP_FEATS, learn_kernel
from gpbayes.data import load_dataset
from gpbayes.evaluate import score
from gpbayes.likelihoods import gaussian
from gpbayes.paths import STUDIES_RESULTS_DIR
from gpbayes.posterior import posterior, summarize
from gpbayes.splits import attach_folds, site_groups

B_BOOT = 2000
RNG = np.random.default_rng(20261216)


def build():
    d = load_dataset()
    direct = attach_folds(d[d.set == "direct"].reset_index(drop=True))
    ctx = d[d.set == "context"].reset_index(drop=True)
    both = pd.concat([direct.assign(_src="direct"), ctx.assign(_src="context")], ignore_index=True)
    both["_site"] = site_groups(both)
    return both[both._src == "direct"].copy(), both[both._src == "context"].copy()


def run_arm(direct, ctx, use_context: bool, label: str):
    rows, parts = [], []
    for k in sorted(direct.site_fold.unique()):
        te = direct[direct.site_fold == k]
        tr = direct[direct.site_fold != k]
        if use_context:
            bad = set(te._site.unique())
            tr = pd.concat([tr, ctx[~ctx._site.isin(bad)]], ignore_index=True)
        t0 = time.time()
        gpb = GPBayes(learn_kernel(tr, verbose=False)).fit(tr)
        mu, sd = gpb.predict(te)
        lp = np.stack([gpb.prior(a, b) for a, b in zip(te.lat, te.lon)]).astype(np.float32)
        parts.append(dict(
            mu=mu, sd=sd, lp=lp, y=te[GP_FEATS].values,
            date=te.date.values, gid=te.gid.values, site=te._site.values,
        ))
        print(f"  [{label}] fold {k}: n_train={len(tr):,} n_test={len(te):,} ({time.time() - t0:.0f}s)", flush=True)

    A = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    ll = gaussian(A["y"], A["mu"], A["sd"])
    err = {}
    for pname, lpz in (("flat", None), ("spatial", A["lp"])):
        s = summarize(posterior(ll, lpz), A["date"])
        rows.append(dict(model=label, prior=pname, n_train_last=len(A["date"]), **score(s, A["date"])))
        err[pname] = np.abs(s["med"] - A["date"])
    return rows, err, A


def paired_bootstrap(err_a, err_b, sites):
    u, inv = np.unique(sites, return_inverse=True)
    by = [np.where(inv == i)[0] for i in range(len(u))]
    out = np.empty(B_BOOT)
    for b in range(B_BOOT):
        w = RNG.multinomial(len(u), np.full(len(u), 1.0 / len(u)))
        idx = np.concatenate([by[i] for i in np.repeat(np.arange(len(u)), w)])
        out[b] = err_b[idx].mean() - err_a[idx].mean()
    return float(out.mean()), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def main() -> None:
    STUDIES_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    direct, ctx = build()
    rows_d, err_d, A = run_arm(direct, ctx, False, "direct only")
    rows_c, err_c, _ = run_arm(direct, ctx, True, "+ contextual")

    df = pd.DataFrame(rows_d + rows_c)
    df.to_csv(STUDIES_RESULTS_DIR / "context_dates.csv", index=False)

    mf, lof, hif = paired_bootstrap(err_d["flat"], err_c["flat"], A["site"])
    ms, los, his = paired_bootstrap(err_d["spatial"], err_c["spatial"], A["site"])
    boot = pd.DataFrame([
        ("flat_boot_delta", mf),
        ("flat_boot_abs_delta", abs(mf)),
        ("flat_boot_ci_lo", lof),
        ("flat_boot_ci_hi", hif),
        ("spatial_boot_delta", ms),
        ("spatial_boot_ci_lo", los),
        ("spatial_boot_ci_hi", his),
    ], columns=["key", "value"])
    boot.to_csv(STUDIES_RESULTS_DIR / "context_dates_bootstrap.csv", index=False)
    print(df.round(2).to_string(index=False))
    print(f"\nPaired bootstrap (flat): {mf:+.1f} y [{lof:+.1f}, {hif:+.1f}]")


if __name__ == "__main__":
    main()
