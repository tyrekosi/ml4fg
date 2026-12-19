"""Inputs for interface/mobest/fields.R: dated genomes with site folds, and the explorer's field grid, in EPSG:3035.

    python interface/mobest/export_inputs.py && Rscript interface/mobest/fields.R

Uses the same projection and folds as studies/mobest_parity, and the grid of results/web/field_fold*.npz, so the
explorer can show mobest's field (Schmid & Schiffels 2023) cell for cell next to GP-Bayes's.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "studies" / "mobest_parity"))
from export_mobest import epsg3035  # noqa: E402
from gpbayes.config import GP_FEATS  # noqa: E402
from gpbayes.data import load_dataset  # noqa: E402
from gpbayes.paths import WEB_RESULTS_DIR  # noqa: E402
from gpbayes.splits import attach_folds  # noqa: E402

OUT = WEB_RESULTS_DIR / "mobest"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d = load_dataset()
    d = attach_folds(d[d.set == "direct"].reset_index(drop=True))
    x, y = epsg3035(d.lat.values, d.lon.values)
    ind = pd.DataFrame(dict(x=x, y=y, z=1950.0 - d.date.values, site_fold=d.site_fold))
    for f in GP_FEATS:
        ind[f] = d[f].values
    ind.to_csv(OUT / "individuals.csv", index=False)

    z = np.load(WEB_RESULTS_DIR / "field_fold0.npz", allow_pickle=True)
    la, lo = np.meshgrid(z["lat"], z["lon"], indexing="ij")
    gx, gy = epsg3035(la.ravel(), lo.ravel())
    pd.DataFrame(dict(x=gx, y=gy)).to_csv(OUT / "grid.csv", index=False)       # lat-major, then lon
    pd.DataFrame(dict(bp=z["t"])).to_csv(OUT / "time.csv", index=False)
    print(f"{len(ind)} genomes, {len(gx)} cells x {len(z['t'])} times -> {OUT}")


if __name__ == "__main__":
    main()
