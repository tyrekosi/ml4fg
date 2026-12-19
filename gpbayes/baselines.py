"""Baseline models: mean date, coverage RF, location kNN, and ancestry/location random forests."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor

from .config import GP_FEATS, KNN_K, PCS, QS, RF_MIN_LEAF, RF_SEED, RF_TREES


def ilr(q):
    """Isometric log-ratio transform of ancestry proportions (n x D simplex -> n x D-1)."""
    q = np.clip(q, 1e-3, None)
    q = q / q.sum(1, keepdims=True)
    l = np.log(q)
    D = q.shape[1]
    return np.stack([np.sqrt(i / (i + 1)) * (l[:, :i].mean(1) - l[:, i]) for i in range(1, D)], 1)


def make_rf():
    return RandomForestRegressor(RF_TREES, min_samples_leaf=RF_MIN_LEAF, n_jobs=-1, random_state=RF_SEED)


def baselines(tr, te):
    preds = {}
    preds["Mean date"] = np.full(len(te), tr.date.mean())
    preds["Coverage only (RF)"] = make_rf().fit(tr[["snps"]], tr.date).predict(te[["snps"]])
    preds[f"Location only (kNN, k={KNN_K})"] = (
        KNeighborsRegressor(KNN_K, weights="distance").fit(tr[["lat", "lon"]], tr.date).predict(te[["lat", "lon"]])
    )
    Qtr, Qte = ilr(tr[QS].values), ilr(te[QS].values)
    preds["TPS-like: ancestry props (RF)"] = make_rf().fit(Qtr, tr.date).predict(Qte)
    preds["Ancestry PCs (RF)"] = make_rf().fit(tr[PCS], tr.date).predict(te[PCS])
    A = lambda d, Q: np.column_stack([d[PCS].values, Q, d[["lat", "lon"]].values])
    preds["Ancestry + location (RF)"] = make_rf().fit(A(tr, Qtr), tr.date).predict(A(te, Qte))
    M = GP_FEATS + ["lat", "lon"]
    preds["PC1-5 + location (RF)"] = make_rf().fit(tr[M], tr.date).predict(te[M])
    return preds
