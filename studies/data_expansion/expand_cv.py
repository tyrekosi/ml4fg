"""Which of the available expansions actually improve dating? Analysis only.

    python studies/data_expansion/expand_cv.py        (after extend_box.py)

Two expansions are available without acquiring any new data:

  contextual   4,418 genomes already in data/processed/features.parquet whose dates are archaeological
               rather than radiocarbon, and which the report never trains on
  extension    1,526 genomes east of the report's 60 E bound, projected onto the report's own PCA basis
               by extend_box.py; 827 of them are radiocarbon dated

Every arm uses the report's kernel search and its canonical site folds, and **is scored on exactly the same
held-out radiocarbon genomes**, so the numbers are comparable to the report's own.

semisup.py found that adding the contextual genomes makes dating slightly worse, and that weighting them by
AADR's stated date sigma changes nothing, because that sigma (median 72 y, against 54 y for radiocarbon)
is implausibly small for an archaeological date. The sigma sweep here tests that directly: if contextual
dates carry real information, downweighting them should at some point beat the baseline instead of merely
converging back to it.

Writes results/studies/data_expansion/expand_cv.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from gpbayes import GPBayes, learn_kernel, metrics, summarize  # noqa: E402
from gpbayes.config import GP_FEATS, N_FOLDS, SCALE  # noqa: E402
from gpbayes.data import load_dataset  # noqa: E402
from gpbayes.paths import RESULTS_DIR  # noqa: E402
from gpbayes.splits import load_folds, site_groups  # noqa: E402

OUT = RESULTS_DIR / "studies" / "data_expansion"
KEEP = ["gid", "lat", "lon", "date", "date_sd", "locality", "set", *GP_FEATS]


class WGP(GPBayes):
    def __init__(self, kernel, alpha, feats=GP_FEATS):
        super().__init__(kernel, feats)
        self.alpha = alpha

    def fit(self, d):
        X = d[["lat", "lon", "date"]].values / SCALE
        self.gp = GaussianProcessRegressor(self.kernel, alpha=self.alpha, normalize_y=True, optimizer=None)
        self.gp.fit(X, d[self.feats].values)
        self.tr = d[["lat", "lon", "date"]].values
        return self


def build() -> pd.DataFrame:
    d = load_dataset()
    d = d[d.set.isin(("direct", "context"))][KEEP].copy()
    d["origin"] = np.where(d.set == "direct", "c14", "ctx")

    f = OUT / "extension_90E.parquet"
    if f.exists():
        e = pd.read_parquet(f)
        e["set"] = np.where(e.method.fillna("").str.strip().str.startswith(("Direct", "Known")), "direct", "context")
        e = e[KEEP].copy()
        e["origin"] = np.where(e.set == "direct", "ext_c14", "ext_ctx")
        d = pd.concat([d, e], ignore_index=True)
    else:
        print(f"note: {f} missing, running without the box extension")

    d = d.drop_duplicates("gid").reset_index(drop=True)
    canon = load_folds().set_index("gid").site_fold
    d["fold"] = d.gid.map(canon)
    d["site_u"] = site_groups(d)

    by_site: dict[int, set[int]] = {}
    for c, g in d[d.origin == "c14"].groupby("site_u"):
        by_site[int(c)] = {int(x) for x in g.fold.dropna()}

    mask = np.ones((len(d), N_FOLDS), bool)
    for i, (o, c, fo) in enumerate(zip(d.origin.values, d.site_u.values, d.fold.values)):
        if o == "c14":
            mask[i, int(fo)] = False
        else:
            for k in by_site.get(int(c), ()):
                mask[i, k] = False
    d["trainable"] = list(mask)
    return d


def arm(d: pd.DataFrame, origins: tuple[str, ...], tag: str, ctx_inflate: float = 1.0) -> dict:
    test = d[d.origin == "c14"].reset_index(drop=True)
    kernel = learn_kernel(test)
    try:
        amp = float(np.sqrt(kernel.k1.k1.constant_value))
        ell = float(np.atleast_1d(kernel.k1.k2.length_scale)[-1])
    except AttributeError:
        amp, ell = 1.0, 1.0

    pool = d[d.origin.isin(origins)]
    pred, lo, hi, crps = (np.zeros(len(test)) for _ in range(4))
    ntr = []
    for k in range(N_FOLDS):
        tr = pool[[m[k] for m in pool.trainable]]
        te = test[test.fold == k]
        if ctx_inflate != 1.0:
            sd = tr.date_sd.fillna(tr.date_sd.median()).to_numpy().astype(float)
            sd = np.where(tr.origin.isin(("ctx", "ext_ctx")).to_numpy(), sd * ctx_inflate, sd)
            a = (amp / ell) ** 2 * (sd / 1000.0) ** 2
            gp = WGP(kernel, np.maximum(a, 1e-10)).fit(tr)
        else:
            gp = GPBayes(kernel).fit(tr)
        s = summarize(gp.posterior(te, "spatial"), te.date.values)
        i = te.index.to_numpy()
        pred[i], lo[i], hi[i], crps[i] = s["pred"], s["lo"], s["hi"], s["crps"]
        ntr.append(len(tr))
    m = metrics(test.date.values, pred, extra=dict(lo=lo, hi=hi, crps=crps))
    print(f"  {tag:38s} train~{int(np.median(ntr)):>6,}  MAE {m['MAE']:7.1f}", flush=True)
    return dict(arm=tag, train_median=int(np.median(ntr)), **{k: round(float(v), 1) for k, v in m.items()})


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d = build()
    print(d.origin.value_counts().to_string(), "\n")
    rows = [
        arm(d, ("c14",), "report: radiocarbon, 60E box"),
        arm(d, ("c14", "ext_c14"), "+ radiocarbon east to 90E"),
        arm(d, ("c14", "ext_c14", "ext_ctx"), "+ everything east to 90E"),
        arm(d, ("c14", "ctx"), "+ contextual (stated sigma)"),
        arm(d, ("c14", "ctx"), "+ contextual, sigma x5", 5.0),
        arm(d, ("c14", "ctx"), "+ contextual, sigma x20", 20.0),
        arm(d, ("c14", "ctx", "ext_c14", "ext_ctx"), "+ everything"),
    ]
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "expand_cv.csv", index=False)
    pd.set_option("display.width", 220)
    print("\nall arms scored on the same held-out radiocarbon genomes:")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
