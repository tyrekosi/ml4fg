"""Step 03: Write canonical site-grouped (1 km linkage) and publication-grouped 5-fold splits.

Outputs:
  data/splits/folds.csv
"""
from __future__ import annotations

import numpy as np

from gpbayes.data import load_dataset
from gpbayes.paths import FOLDS_PATH, SPLITS_DIR
from gpbayes.splits import make_folds


def main() -> None:
    d = load_dataset()
    d = d[d.set == "direct"].reset_index(drop=True)
    f = make_folds(d)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    f.to_csv(FOLDS_PATH, index=False)
    print(f"wrote {FOLDS_PATH}: n={len(f)}, sites={f.site.nunique()}, pubs={f.pub.nunique()}")
    print("  site folds :", np.bincount(f.site_fold))
    print("  study folds:", np.bincount(f.study_fold))


if __name__ == "__main__":
    main()
