"""Step 05: Site-grouped 5-fold CV and 4,500-5,000 BP temporal block holdout.

Outputs:
  results/table_cv.csv
  results/table_block.csv
  results/oof_predictions.parquet
  results/posteriors_fold0.npy
"""
from __future__ import annotations

import time
import numpy as np
import pandas as pd

from gpbayes import GPBayes, learn_kernel, metrics, summarize
from gpbayes.baselines import baselines
from gpbayes.data import load_dataset
from gpbayes.paths import RESULTS_DIR
from gpbayes.splits import attach_folds, block_split, site_splits


def run_split(tr, te, kernel):
    preds = baselines(tr, te)
    gp = GPBayes(kernel).fit(tr)
    extras, posts = {}, {}
    for pr in ("flat", "spatial"):
        P = gp.posterior(te, pr)
        s = summarize(P, te.date.values)
        name = f"GP-Bayes, {pr} prior"
        preds[name] = s["pred"]
        extras[name] = s
        posts[name] = P
    return preds, extras, posts


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    d = load_dataset()
    d = d[d.set == "direct"].reset_index(drop=True)
    d = attach_folds(d)
    d["fold"] = d.site_fold

    oof = d[["gid", "date", "lat", "lon", "region", "snps", "fold"]].copy()
    for k, (tr, te) in enumerate(site_splits(d)):
        t0 = time.time()
        kernel = learn_kernel(tr)
        p, x, post = run_split(tr, te, kernel)
        for m in p:
            oof.loc[te.index, m] = p[m]
        for m in x:
            for key in ("lo", "hi", "crps", "pit"):
                oof.loc[te.index, f"{m}|{key}"] = x[m][key]
        if k == 0:
            np.save(RESULTS_DIR / "posteriors_fold0.npy", post["GP-Bayes, flat prior"])
            oof.loc[te.index, "in_fold0_post"] = np.arange(len(te))
        print(f"fold {k}: n_test={len(te)} ({time.time() - t0:.0f}s)", flush=True)
    oof.to_parquet(RESULTS_DIR / "oof_predictions.parquet")

    models = [c for c in oof.columns if c not in d.columns and "|" not in c and c != "in_fold0_post"]
    rows = []
    for m in models:
        ex = {k: oof[f"{m}|{k}"].values for k in ("lo", "hi", "crps")} if m.startswith("GP") else None
        rows.append(dict(model=m, **metrics(oof.date.values, oof[m].values, ex)))
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS_DIR / "table_cv.csv", index=False)
    print("\n=== Site-grouped 5-fold CV ===\n", res.round(1).to_string(index=False))

    tr, te = block_split(d)
    kernel = learn_kernel(tr)
    p, x, _ = run_split(tr, te, kernel)
    resb = pd.DataFrame([dict(model=m, **metrics(te.date.values, p[m], x.get(m))) for m in p])
    resb.to_csv(RESULTS_DIR / "table_block.csv", index=False)
    print(f"\n=== Temporal block 4500-5000 BP (n_test={len(te)}) ===\n", resb.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
