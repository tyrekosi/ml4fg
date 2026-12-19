"""Held-out ancestry fields for the web explorer, one per site fold.

The report scores every genome with a model that never saw its site (5 site-grouped folds). The explorer
does the same: for fold k it fits the GP and the spatial prior on the other four folds, exactly as
pipeline step 06's predict_split does, and evaluates the field on a lat x lon x date grid. A genome is
then read backwards through the field that held out its own fold, so the page shows the posterior the report scored.

The spatial prior is not stored: the page computes it exactly from the other folds' genomes.

It also stores each held-out genome's exact log-likelihood at its true findspot on the 50-year date grid,
so the walkthrough at the real findspot shows the report's posterior to the year; the grid is used only when
the pin is moved.

Writes results/web/field_fold{k}.npz (k = 0..4): lat, lon, t, mean, sd (float32), kernel, gid, loglik.
"""
from __future__ import annotations

import sys
import time
import numpy as np

from gpbayes import GPBayes, GP_FEATS, learn_kernel
from gpbayes.data import load_dataset
from gpbayes.paths import WEB_RESULTS_DIR
from gpbayes.splits import attach_folds, site_splits

LAT = np.arange(30.0, 71.0, 1.0)
LON = np.arange(-15.0, 61.0, 1.0)
T = np.arange(0.0, 10_001.0, 250.0)


def main() -> None:
    WEB_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    d = attach_folds(load_dataset().query("set == 'direct'").reset_index(drop=True))
    only = {int(a) for a in sys.argv[1:]}
    LA, LO, TT = np.meshgrid(LAT, LON, T, indexing="ij")
    for k, (tr, te) in enumerate(site_splits(d)):
        if only and k not in only:
            continue
        t0 = time.time()
        kern = learn_kernel(tr)
        gpb = GPBayes(kern).fit(tr)
        mu, sd = gpb.predict_points(LA.ravel(), LO.ravel(), TT.ravel(), chunk=10_000)
        shape = LA.shape + (len(GP_FEATS),)
        ll = gpb.loglik(te).astype(np.float32)  # exact held-out log-likelihood at each true findspot
        np.savez_compressed(
            WEB_RESULTS_DIR / f"field_fold{k}.npz",
            lat=LAT, lon=LON, t=T,
            mean=mu.reshape(shape).astype(np.float32),
            sd=sd.reshape(shape).astype(np.float32),
            kernel=str(kern),
            gid=te.gid.values.astype(str),
            loglik=ll,
        )
        print(f"fold {k}: n_train={len(tr)}, {time.time() - t0:.0f}s, kernel {kern}", flush=True)


if __name__ == "__main__":
    main()
