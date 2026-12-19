"""Detect posterior peaks on held-out GP arrays and compare median, mode, and best-peak errors.

Outputs:
  results/studies/multimodality.csv
  results/studies/multimodality_per_sample.parquet
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from gpbayes.config import GRID
from gpbayes.evaluate import load_arrays
from gpbayes.likelihoods import gaussian
from gpbayes.paths import STUDIES_RESULTS_DIR
from gpbayes.posterior import posterior

HALF = 250.0
MIN_SHARE = 0.05
SPLITS = ("site", "study", "block")


def find_posterior_peaks(P, min_share=MIN_SHARE, half=HALF):
    k = int(round(half / (GRID[1] - GRID[0])))
    out = []
    for p in P:
        loc = np.where((p[1:-1] >= p[:-2]) & (p[1:-1] > p[2:]))[0] + 1
        rows = [(int(i), float(p[max(0, i - k):i + k + 1].sum())) for i in loc]
        out.append(sorted([r for r in rows if r[1] >= min_share], key=lambda r: -r[1]))
    return out


def summarize_peaks(P, y, label):
    pk = find_posterior_peaks(P)
    cdf = np.cumsum(P, 1)
    med = GRID[(cdf >= 0.5).argmax(1)].astype(float)
    mode = np.array([GRID[p[0][0]] if p else np.nan for p in pk], float)
    best = np.array([min((abs(GRID[i] - t) for i, _ in p), default=np.nan) for p, t in zip(pk, y)], float)
    npk = np.array([len(p) for p in pk])
    multi = npk > 1
    in_peak = np.array([any(abs(GRID[i] - t) <= HALF for i, _ in p) for p, t in zip(pk, y)])
    in_med = np.abs(med - y) <= HALF

    rows = []
    for name, m in (("all", np.ones(len(y), bool)), ("single-peak", ~multi), ("multi-peak", multi)):
        if not m.sum():
            continue
        rows.append(dict(
            split=label,
            subset=name,
            n=int(m.sum()),
            share=float(100.0 * m.mean()),
            mae_median=float(np.abs(med - y)[m].mean()),
            mae_mode=float(np.nanmean(np.abs(mode - y)[m])),
            mae_best_peak=float(np.nanmean(best[m])),
            truth_within_250_of_median=float(100.0 * in_med[m].mean()),
            truth_within_250_of_some_peak=float(100.0 * in_peak[m].mean()),
            median_in_a_peak=float(100.0 * np.array(
                [any(abs(GRID[i] - mm) <= HALF for i, _ in p) for p, mm in zip(pk, med)]
            )[m].mean()),
        ))
    per = pd.DataFrame(dict(
        split=label, n_peaks=npk, median=med, mode=mode, truth=y,
        err_median=np.abs(med - y), err_mode=np.abs(mode - y), err_best_peak=best,
    ))
    return pd.DataFrame(rows), per


def main() -> None:
    STUDIES_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tabs, pers = [], []
    for split in SPLITS:
        A = load_arrays(split)
        ll = gaussian(A["y"], A["mu"], A["sd"])
        y = A["date"].astype(float)
        for prior, lp in (("flat", None), ("spatial", A["lp"])):
            t, per = summarize_peaks(posterior(ll, lp), y, f"{split}/{prior}")
            tabs.append(t)
            pers.append(per.assign(prior=prior, gid=A["gid"]))
    tab = pd.concat(tabs, ignore_index=True)
    pd.concat(pers, ignore_index=True).to_parquet(STUDIES_RESULTS_DIR / "multimodality_per_sample.parquet")
    tab.to_csv(STUDIES_RESULTS_DIR / "multimodality.csv", index=False)
    print(tab.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
