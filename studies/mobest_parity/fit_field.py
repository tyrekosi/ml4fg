"""Fit the per-PC Matern-3/2 equal-area GP field on canonical site folds (feature parity with MOBEST).

Outputs:
  results/studies/field_per_pc_matern32_eq_site.npz
"""
from __future__ import annotations

import time
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as C, Matern, WhiteKernel

from gpbayes.config import GP_FEATS, GRID, KERNEL_SEED, KERNEL_SUBSAMPLE
from gpbayes.data import load_dataset
from gpbayes.paths import STUDIES_RESULTS_DIR
from gpbayes.splits import attach_folds, site_splits


def coords_eq(lat, lon, t):
    """Equal-area sinusoidal projection in 1,000-km units + time in 1,000-yr units."""
    y_k = lat * 111.32 / 1000.0
    x_k = (lon - 15.0) * 111.32 * np.cos(np.radians(lat)) / 1000.0
    return np.column_stack([y_k, x_k, t / 1000.0])


def fit_predict_1d(X_tr, y_tr, X_te, n_sub=KERNEL_SUBSAMPLE, seed=KERNEL_SEED, chunk=20_000):
    ym, ys = y_tr.mean(), y_tr.std()
    yn = (y_tr - ym) / ys
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X_tr), min(n_sub, len(X_tr)), replace=False)
    kern0 = C(1.0, (1e-3, 1e2)) * Matern([1.0, 1.0, 1.0], (1e-2, 1e2), nu=1.5) + WhiteKernel(0.3, (1e-3, 10.0))
    gp_opt = GaussianProcessRegressor(kern0, normalize_y=False, n_restarts_optimizer=1, random_state=seed)
    gp_opt.fit(X_tr[idx], yn[idx])

    gp = GaussianProcessRegressor(gp_opt.kernel_, normalize_y=False, optimizer=None)
    gp.fit(X_tr, yn)
    mus, sds = [], []
    for i in range(0, len(X_te), chunk):
        m, s = gp.predict(X_te[i:i + chunk], return_std=True)
        mus.append(m)
        sds.append(s)
    return np.concatenate(mus) * ys + ym, np.concatenate(sds) * ys


def main() -> None:
    STUDIES_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    d = load_dataset()
    d = attach_folds(d[d.set == "direct"].reset_index(drop=True))
    G = len(GRID)
    parts = []
    for k, (tr, te) in enumerate(site_splits(d)):
        t0 = time.time()
        X_tr = coords_eq(tr.lat.values, tr.lon.values, tr.date.values)
        X_te = coords_eq(np.repeat(te.lat.values, G), np.repeat(te.lon.values, G), np.tile(GRID, len(te)))
        mu_k, sd_k = [], []
        for feat in GP_FEATS:
            m, s = fit_predict_1d(X_tr, tr[feat].values, X_te)
            mu_k.append(m.reshape(len(te), G))
            sd_k.append(s.reshape(len(te), G))
        parts.append(dict(
            mu=np.stack(mu_k, -1).astype(np.float32),
            sd=np.stack(sd_k, -1).astype(np.float32),
            y=te[GP_FEATS].values.astype(np.float32),
            date=te.date.values,
            gid=te.gid.values,
            fold=np.full(len(te), k),
        ))
        print(f"fold {k} done ({time.time() - t0:.0f}s)", flush=True)
    A = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    out = STUDIES_RESULTS_DIR / "field_per_pc_matern32_eq_site.npz"
    np.savez_compressed(out, **A)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
