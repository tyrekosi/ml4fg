"""Check GP-Bayes's Mesolithic (>8,000 BP) performance against the best random forest.

Outputs:
  results/studies/mesolithic_check.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from gpbayes.paths import FOLDS_PATH, RESULTS_DIR, STUDIES_RESULTS_DIR

GP, GPS, RF = "GP-Bayes, flat prior", "GP-Bayes, spatial prior", "Ancestry + location (RF)"


def main() -> None:
    STUDIES_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    o = pd.read_parquet(RESULTS_DIR / "oof_predictions.parquet")
    o = o.merge(pd.read_csv(FOLDS_PATH)[["gid", "site"]], on="gid")
    old, young = o[o.date >= 8000], o[o.date < 8000]
    rows = []
    for m in (GP, GPS, RF):
        cov = (
            float(((old.date >= old[m + "|lo"]) & (old.date <= old[m + "|hi"])).mean())
            if m + "|lo" in o
            else np.nan
        )
        rows.append(dict(
            model=m,
            n_old=len(old),
            sites_old=int(old.site.nunique()),
            mae_old=float(np.abs(old[m] - old.date).mean()),
            bias_old=float((old[m] - old.date).mean()),
            bias_youngest=float((o[o.date < 2000][m] - o[o.date < 2000].date).mean()),
            false_old=int((young[m] >= 8000).sum()),
            recall_old=float((old[m] >= 8000).mean()),
            precision_old=float(((o[m] >= 8000) & (o.date >= 8000)).sum() / max((o[m] >= 8000).sum(), 1)),
            cov90_old=cov,
        ))
    t = pd.DataFrame(rows)

    rng = np.random.default_rng(20261216)
    diff = (np.abs(old[GP] - old.date) - np.abs(old[RF] - old.date)).groupby(old.site).agg(["sum", "count"])
    B = [
        (w * diff["sum"]).sum() / (w * diff["count"]).sum()
        for w in (rng.multinomial(len(diff), np.ones(len(diff)) / len(diff)) for _ in range(2000))
    ]
    t["gp_flat_minus_rf"] = float(diff["sum"].sum() / diff["count"].sum())
    t["ci_lo"], t["ci_hi"] = float(np.percentile(B, 2.5)), float(np.percentile(B, 97.5))
    t["gp_flat_cov90_younger"] = float(((young.date >= young[GP + "|lo"]) & (young.date <= young[GP + "|hi"])).mean())
    t.to_csv(STUDIES_RESULTS_DIR / "mesolithic_check.csv", index=False)
    print(t.round(3).T.to_string())


if __name__ == "__main__":
    main()
