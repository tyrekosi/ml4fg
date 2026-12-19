"""Compare GP-Bayes fields against MOBEST on identical inputs, site folds, and flat prior.

Outputs:
  results/studies/field_vs_mobest.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from gpbayes.likelihoods import gaussian
from gpbayes.paths import FOLDS_PATH, RESULTS_DIR, STUDIES_RESULTS_DIR, VALIDATION_DIR
from gpbayes.posterior import posterior, summarize


def main() -> None:
    STUDIES_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    f = pd.read_csv(FOLDS_PATH)
    mob = pd.read_csv(RESULTS_DIR / "mobest/mobest_per_sample_default.csv")
    mob = mob[mob.split == "site_fold"][["gid", "date_bp", "med"]].rename(columns={"med": "mob"})
    rng = np.random.default_rng(20261216)

    fields = [
        ("baseline_shared", "report's RBF (PC1-5)", 5, VALIDATION_DIR / "arrays_site.npz"),
        ("per_pc_matern32_eq", "per-PC Matern3/2 equal-area (PC1-5)", 5, STUDIES_RESULTS_DIR / "field_per_pc_matern32_eq_site.npz"),
    ]
    rows = []
    for _, label, nf, path in fields:
        z = np.load(path, allow_pickle=True)
        ll = gaussian(z["y"], z["mu"], z["sd"])
        s = summarize(posterior(ll, None), z["date"])
        d = pd.DataFrame({"gid": z["gid"], "ours": np.abs(s["med"] - z["date"])}).merge(mob, on="gid").merge(f[["gid", "site"]], on="gid")
        e_o, e_m = d.ours.values, np.abs(d.mob - d.date_bp).values
        u, inv = np.unique(d.site.values, return_inverse=True)
        by = [np.where(inv == i)[0] for i in range(len(u))]
        bs = []
        for _ in range(2000):
            w = rng.multinomial(len(u), np.full(len(u), 1.0 / len(u)))
            idx = np.concatenate([by[i] for i in np.repeat(np.arange(len(u)), w)])
            bs.append(e_o[idx].mean() - e_m[idx].mean())
        rows.append(dict(
            field=label,
            feats=nf,
            ours=float(e_o.mean()),
            mobest=float(e_m.mean()),
            diff=float(np.mean(bs)),
            lo=float(np.percentile(bs, 2.5)),
            hi=float(np.percentile(bs, 97.5)),
        ))
    r = pd.DataFrame(rows)
    r.to_csv(STUDIES_RESULTS_DIR / "field_vs_mobest.csv", index=False)
    print(r.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
