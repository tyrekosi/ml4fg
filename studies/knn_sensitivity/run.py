"""Location-only kNN sensitivity sweep across k = 5..200 on canonical site-grouped folds.

Outputs:
  results/studies/knn_sensitivity.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor

from gpbayes.config import KNN_SWEEP_KS
from gpbayes.data import load_dataset
from gpbayes.paths import STUDIES_RESULTS_DIR
from gpbayes.posterior import metrics
from gpbayes.splits import attach_folds, site_splits


def main() -> None:
    STUDIES_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    d = load_dataset()
    d = attach_folds(d[d.set == "direct"].reset_index(drop=True))
    folds = site_splits(d)

    rows = []
    for k in KNN_SWEEP_KS:
        pred = np.empty(len(d))
        for tr, te in folds:
            pred[te.index] = (
                KNeighborsRegressor(k, weights="distance")
                .fit(tr[["lat", "lon"]], tr.date)
                .predict(te[["lat", "lon"]])
            )
        rows.append(dict(k=k, **metrics(d.date.values, pred)))

    df = pd.DataFrame(rows)
    df.to_csv(STUDIES_RESULTS_DIR / "knn_sensitivity.csv", index=False)
    print(df.round(1).to_string(index=False))
    print(f"\nRange across k={min(KNN_SWEEP_KS)}-{max(KNN_SWEEP_KS)}: "
          f"{df.MAE.min():,.0f} - {df.MAE.max():,.0f} years")


if __name__ == "__main__":
    main()
