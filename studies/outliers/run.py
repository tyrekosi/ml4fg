"""Evaluate the GP field's misfit score on 275 training-withheld AADR-labelled genetic outliers.

Outputs:
  results/studies/outlier_migrants.csv
  results/studies/outlier_migrants_per_sample.parquet
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2, mannwhitneyu

from gpbayes import GPBayes, GP_FEATS, learn_kernel, summarize
from gpbayes.config import (
    BAD_GROUP_RE,
    DATE_BOUNDS_BP,
    LAT_BOUNDS,
    LON_BOUNDS,
    MIN_SNPS_ANCIENT,
    N_FOLDS,
    PASS_ASSESSMENTS,
)
from gpbayes.data import load_dataset
from gpbayes.paths import ANNO_PATH, STUDIES_RESULTS_DIR
from gpbayes.project import project_aadr_rows
from gpbayes.splits import attach_folds

OUTLIER_RE = r"(?-i:[-_]o)|outlier"
NOT_OUTLIER_RE = r"^Ignore|contam|_lc\b"


def labelled_outliers(d: pd.DataFrame) -> pd.DataFrame:
    raw = pd.read_csv(ANNO_PATH, sep="\t", low_memory=False, dtype=str)
    cols = {0: "gid", 2: "iid", 9: "method", 10: "date", 14: "group", 15: "locality",
            17: "lat", 18: "lon", 29: "snps", 47: "assess"}
    a = raw.iloc[:, list(cols)].copy()
    a.columns = list(cols.values())
    a["row"] = np.arange(len(a))
    for c in ("date", "lat", "lon", "snps"):
        a[c] = pd.to_numeric(a[c], errors="coerce")
    a = a[
        ~a.method.str.startswith("Modern", na=False)
        & a.method.str.startswith("Direct", na=False)
        & a.lat.between(*LAT_BOUNDS)
        & a.lon.between(*LON_BOUNDS)
        & a.date.between(*DATE_BOUNDS_BP)
        & a.assess.str.strip().isin(PASS_ASSESSMENTS)
        & (a.snps >= MIN_SNPS_ANCIENT)
    ]
    g = a.group.fillna("")
    a = a[g.str.contains(OUTLIER_RE, regex=True) & ~g.str.contains(NOT_OUTLIER_RE, regex=True, case=False)]
    a = a.sort_values("snps", ascending=False).drop_duplicates("iid")
    a = a[~a.iid.isin(d.iid)].reset_index(drop=True)
    pcs, _ = project_aadr_rows(a.row.values)
    for k in range(pcs.shape[1]):
        a[f"PC{k + 1}"] = pcs[:, k]

    by_loc = d.groupby("locality").site_fold.first()
    by_xy = d.assign(k=d.lat.round(3).astype(str) + "_" + d.lon.round(3).astype(str)).groupby("k").site_fold.first()
    f = a.locality.map(by_loc).fillna((a.lat.round(3).astype(str) + "_" + a.lon.round(3).astype(str)).map(by_xy))
    rng = np.random.default_rng(0)
    a["site_fold"] = f.fillna(pd.Series(rng.integers(0, N_FOLDS, len(a)), index=a.index)).astype(int)
    assert a.group.str.contains(BAD_GROUP_RE).all()
    return a


def main() -> None:
    STUDIES_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    d = load_dataset()
    d = attach_folds(d[d.set == "direct"].reset_index(drop=True))
    o = labelled_outliers(d)
    both = pd.concat([d.assign(outlier=False), o.assign(outlier=True)], ignore_index=True)

    res = []
    for k in range(N_FOLDS):
        tr = d[d.site_fold != k]
        te = both[both.site_fold == k].reset_index(drop=True)
        gp = GPBayes(learn_kernel(tr, verbose=False)).fit(tr)
        mu, sd = gp.predict_points(te.lat.values, te.lon.values, te.date.values)
        misfit = (((te[GP_FEATS].values - mu) / sd) ** 2).sum(1)
        s = summarize(gp.posterior(te, prior="flat"), te.date.values)
        res.append(pd.DataFrame(dict(
            gid=te.gid,
            outlier=te.outlier,
            group=te.group,
            date=te.date,
            misfit=misfit,
            misfit_p=chi2.sf(misfit, len(GP_FEATS)),
            abs_err=np.abs(s["med"] - te.date.values),
            cov90=(te.date.values >= s["lo"]) & (te.date.values <= s["hi"]),
        )))
        print(f"fold {k} done", flush=True)

    r = pd.concat(res, ignore_index=True)
    r.to_parquet(STUDIES_RESULTS_DIR / "outlier_migrants_per_sample.parquet")
    o_, n_ = r[r.outlier], r[~r.outlier]
    u = mannwhitneyu(o_.misfit, n_.misfit, alternative="greater")
    auc = float(u.statistic / (len(o_) * len(n_)))
    summ = pd.DataFrame([
        dict(
            group=label,
            n=len(x),
            misfit_median=float(x.misfit.median()),
            flagged_p01=float(100.0 * (x.misfit_p < 0.01).mean()),
            date_mae=float(x.abs_err.mean()),
            date_cov90=float(100.0 * x.cov90.mean()),
        )
        for label, x in (("labelled outliers", o_), ("other individuals", n_))
    ])
    summ["misfit_AUC"] = [auc, np.nan]
    summ.to_csv(STUDIES_RESULTS_DIR / "outlier_migrants.csv", index=False)
    print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
