"""Does adding the contextually dated genomes help? Analysis only.

    python studies/data_expansion/semisup.py

The report fits its field on the 4,238 radiocarbon-dated genomes and ignores the 4,418 whose dates are
archaeological. Those 4,418 already have PCs in data/processed/features.parquet; they are simply never used.
This asks whether training on them improves dating, holding everything else fixed.

Three arms, the report's own kernel search and site-grouped folds:

  direct only            the report: train on radiocarbon genomes
  + contextual           train on both, dates treated as exact (what the model already does)
  + contextual, weighted train on both, with contextual dates downweighted

Weighting: a date is a GP *input*, so an uncertain date is an errors-in-variables problem, not label noise.
To first order it inflates output variance by (df/dt * sigma_t)^2, and for an RBF the derivative scales as
amplitude / length_scale, so each genome gets alpha_i = (amp/ell_t)^2 * (date_sd_i / 1000 y)^2 added to the
noise sklearn already carries. Radiocarbon genomes get the same treatment with their own (smaller) sigma, so
the two kinds of genome are handled by one rule rather than a hand-set weight.

**Every arm is scored on held-out radiocarbon genomes only**, so the numbers stay comparable to the report's
and contextual dates are never used as ground truth.

Leakage: the canonical folds in data/splits/folds.csv cover radiocarbon genomes only. Sites are re-linked over
the union (1 km, or a shared locality name), and a contextual genome is kept out of training whenever any
radiocarbon genome it shares a site with is being tested. Radiocarbon genomes keep their canonical folds, so
the test sets are identical to the report's.

Writes results/studies/data_expansion/semisup.csv.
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
from gpbayes.splits import attach_folds, load_folds, site_groups  # noqa: E402

OUT = RESULTS_DIR / "studies" / "data_expansion"


class WeightedGPBayes(GPBayes):
    """GPBayes with per-genome noise, for genomes whose date is less certain."""

    def __init__(self, kernel, alpha, feats=GP_FEATS):
        super().__init__(kernel, feats)
        self.alpha = alpha

    def fit(self, d):
        X = d[["lat", "lon", "date"]].values / SCALE
        self.gp = GaussianProcessRegressor(self.kernel, alpha=self.alpha, normalize_y=True, optimizer=None)
        self.gp.fit(X, d[self.feats].values)
        self.tr = d[["lat", "lon", "date"]].values
        return self


def kernel_scales(kernel) -> tuple[float, float]:
    """Amplitude and time length-scale of amp**2 * RBF(ard) + White, with a safe fallback."""
    try:
        amp = float(np.sqrt(kernel.k1.k1.constant_value))
        ell_t = float(np.atleast_1d(kernel.k1.k2.length_scale)[-1])
        return amp, ell_t
    except AttributeError:
        return 1.0, 1.0


def build() -> pd.DataFrame:
    """Radiocarbon and contextual genomes, with a fold mask saying when each may be trained on."""
    d = load_dataset()
    d = d[d.set.isin(("direct", "context"))].reset_index(drop=True)
    canon = load_folds().set_index("gid").site_fold

    comp = site_groups(d)
    d["site_u"] = comp
    d["fold"] = d.gid.map(canon)

    # for each linked site, the canonical folds of the radiocarbon genomes sitting in it
    by_site: dict[int, set[int]] = {}
    for c, g in d[d.set == "direct"].groupby("site_u"):
        by_site[int(c)] = set(int(x) for x in g.fold.dropna())

    mask = np.ones((len(d), N_FOLDS), bool)          # mask[i, k]: genome i may train when fold k is held out
    for i, (st, c, f) in enumerate(zip(d.set.values, d.site_u.values, d.fold.values)):
        if st == "direct":
            mask[i, int(f)] = False                  # a tested genome never trains on its own fold
        else:
            for k in by_site.get(int(c), ()):
                mask[i, k] = False                   # shares a site with genomes tested in fold k
    d["trainable"] = list(mask)
    return d


def run(d: pd.DataFrame, use_context: bool, weighted: bool, tag: str) -> dict:
    direct = d[d.set == "direct"].reset_index(drop=True)
    kernel = learn_kernel(direct)                    # same kernel search in every arm
    amp, ell_t = kernel_scales(kernel)
    pool = d if use_context else d[d.set == "direct"]
    pred, lo, hi, crps = (np.zeros(len(direct)) for _ in range(4))
    ntr = []
    for k in range(N_FOLDS):
        tr = pool[[m[k] for m in pool.trainable]]
        te = direct[direct.fold == k]
        if weighted:
            a = (amp / ell_t) ** 2 * (tr.date_sd.fillna(tr.date_sd.median()).to_numpy() / 1000.0) ** 2
            gp = WeightedGPBayes(kernel, np.maximum(a, 1e-10)).fit(tr)
        else:
            gp = GPBayes(kernel).fit(tr)
        s = summarize(gp.posterior(te, "spatial"), te.date.values)
        idx = te.index.to_numpy()
        pred[idx], lo[idx], hi[idx], crps[idx] = s["pred"], s["lo"], s["hi"], s["crps"]
        ntr.append(len(tr))
        print(f"  {tag}: fold {k} trained on {len(tr):,}, tested on {len(te):,}", flush=True)
    m = metrics(direct.date.values, pred, extra=dict(lo=lo, hi=hi, crps=crps))
    return dict(arm=tag, train_median=int(np.median(ntr)), tested=len(direct),
                **{k: round(float(v), 1) for k, v in m.items()})


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d = build()
    print(f"radiocarbon {int((d.set == 'direct').sum()):,} | contextual {int((d.set == 'context').sum()):,}"
          f" | linked sites {d.site_u.nunique():,}\n")
    rows = [run(d, False, False, "direct only (report)"),
            run(d, True, False, "+ contextual"),
            run(d, True, True, "+ contextual, weighted")]
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "semisup.csv", index=False)
    pd.set_option("display.width", 220)
    print("\nscored on held-out radiocarbon genomes only:")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
