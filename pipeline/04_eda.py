"""Step 04: Summary EDA statistics (compute only; plotting lives in figures/).

Outputs:
  results/eda_stats.csv
  results/region_counts.csv
"""
from __future__ import annotations

import pandas as pd
from scipy.stats import spearmanr

from gpbayes.data import load_dataset
from gpbayes.paths import RESULTS_DIR


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    d = load_dataset()
    dr = d[d.set == "direct"]

    stats = [(f"direct date quantile {q}", float(dr.date.quantile(q))) for q in (0.1, 0.25, 0.5, 0.75, 0.9)]
    stats.append(("direct date sd (median)", float(dr.date_sd.median())))
    rho, _ = spearmanr(dr.date, dr.snps)
    stats.append(("spearman date~snps", float(rho)))

    pd.DataFrame(stats, columns=["stat", "value"]).to_csv(RESULTS_DIR / "eda_stats.csv", index=False)
    counts = dr.groupby("region").agg(
        n=("iid", "size"),
        sites=("locality", "nunique"),
        median_date=("date", "median"),
        median_snps=("snps", "median"),
    )
    counts.to_csv(RESULTS_DIR / "region_counts.csv")
    print(pd.DataFrame(stats, columns=["stat", "value"]).to_string(index=False))


if __name__ == "__main__":
    main()
