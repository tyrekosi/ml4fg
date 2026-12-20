"""Is 'field on everything, prior on radiocarbon' really better than the report? Analysis only.

    python studies/data_expansion/best_config.py

prior_source.py found that the 4,418 contextually dated genomes improve the ancestry field but damage the
date prior, because spatial_log_prior is a kernel density over training dates and those genomes are heavily
skewed to recent millennia. Fitting the field on everything while leaving the prior on radiocarbon genomes
gave MAE 852.5 against the report's 858.5.

6 years on a 858-year error is 0.7%, which is well inside the range where a difference can be noise. This
re-runs the arms keeping every genome's prediction, then compares them paired, on the same genomes, with a
Wilcoxon signed-rank test on absolute errors and a paired bootstrap over sites (not genomes: errors are
correlated within a site, so resampling genomes would overstate the precision).

Writes results/studies/data_expansion/best_config.csv and oof_best.parquet.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "studies" / "data_expansion"))
from expand_cv import build  # noqa: E402

from gpbayes import GPBayes, learn_kernel, metrics, summarize  # noqa: E402
from gpbayes.config import N_FOLDS  # noqa: E402
from gpbayes.paths import RESULTS_DIR  # noqa: E402

OUT = RESULTS_DIR / "studies" / "data_expansion"
COORDS = ["lat", "lon", "date"]
BOOT = 4000
RNG = np.random.default_rng(20261219)


def oof(d: pd.DataFrame, field: tuple[str, ...], prior: tuple[str, ...], tag: str):
    test = d[d.origin == "c14"].reset_index(drop=True)
    kernel = learn_kernel(test)
    fpool, ppool = d[d.origin.isin(field)], d[d.origin.isin(prior)]
    pred, lo, hi, crps = (np.zeros(len(test)) for _ in range(4))
    for k in range(N_FOLDS):
        ftr = fpool[[m[k] for m in fpool.trainable]]
        ptr = ppool[[m[k] for m in ppool.trainable]]
        te = test[test.fold == k]
        gp = GPBayes(kernel).fit(ftr)
        gp.tr = ptr[COORDS].values
        s = summarize(gp.posterior(te, "spatial"), te.date.values)
        i = te.index.to_numpy()
        pred[i], lo[i], hi[i], crps[i] = s["pred"], s["lo"], s["hi"], s["crps"]
    m = metrics(test.date.values, pred, extra=dict(lo=lo, hi=hi, crps=crps))
    print(f"  {tag:36s} MAE {m['MAE']:7.1f}", flush=True)
    return test, pred, dict(arm=tag, **{k: round(float(v), 1) for k, v in m.items()})


def paired(y, a, b, site):
    """a minus b, paired: Wilcoxon on absolute errors and a bootstrap resampling whole sites."""
    ea, eb = np.abs(y - a), np.abs(y - b)
    diff = ea - eb
    stat = wilcoxon(ea, eb)
    groups = [np.asarray(v) for v in pd.Series(site).groupby(site).indices.values()]
    deltas = np.empty(BOOT)
    for i in range(BOOT):
        pick = RNG.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[j] for j in pick])
        deltas[i] = diff[idx].mean()
    return dict(mae_delta=float(diff.mean()), ci_lo=float(np.percentile(deltas, 2.5)),
                ci_hi=float(np.percentile(deltas, 97.5)), wilcoxon_p=float(stat.pvalue),
                better_frac=float((diff < 0).mean()))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d = build()
    C = ("c14",)
    arms = {
        "report (field + prior: radiocarbon)": (C, C),
        "field + contextual, prior radiocarbon": (("c14", "ctx"), C),
        "field + contextual + east 90E, prior radiocarbon": (("c14", "ctx", "ext_c14", "ext_ctx"), C),
    }
    rows, preds, test = [], {}, None
    for tag, (f, p) in arms.items():
        test, pr, m = oof(d, f, p, tag)
        preds[tag] = pr
        rows.append(m)

    base = list(arms)[0]
    y, site = test.date.values, test.site_u.values
    print(f"\npaired against the report, bootstrap over {pd.Series(site).nunique():,} sites "
          f"({BOOT:,} resamples); negative = better:")
    for tag in list(arms)[1:]:
        s = paired(y, preds[tag], preds[base], site)
        rows[list(arms).index(tag)].update(s)
        sig = "significant" if s["ci_hi"] < 0 else "not significant"
        print(f"  {tag}\n    MAE change {s['mae_delta']:+.1f} y  95% CI [{s['ci_lo']:+.1f}, {s['ci_hi']:+.1f}]"
              f"  Wilcoxon p={s['wilcoxon_p']:.3g}  better on {100*s['better_frac']:.1f}% of genomes  -> {sig}")

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "best_config.csv", index=False)
    pd.DataFrame({"gid": test.gid, "date": y, "site": site,
                  **{t: p for t, p in preds.items()}}).to_parquet(OUT / "oof_best.parquet")
    pd.set_option("display.width", 240)
    print("\n" + out.to_string(index=False))


if __name__ == "__main__":
    main()
