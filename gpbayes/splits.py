"""Canonical train/test splits: 1 km site-grouped CV, publication-grouped CV, and temporal block holdout."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .config import BLOCK_WINDOW_BP, N_FOLDS, SITE_LINK_KM, SITE_SPLIT_SEED, STUDY_SPLIT_SEED
from .paths import ANNO_PATH, FOLDS_PATH

BLOCK = BLOCK_WINDOW_BP
LINK_KM = SITE_LINK_KM


def publications(gids):
    anno = pd.read_csv(ANNO_PATH, sep="\t", dtype=str, usecols=[0, 5], low_memory=False)
    anno.columns = ["gid", "pub"]
    return pd.Series(gids).map(anno.set_index("gid").pub).fillna("unknown").values


def site_groups(d, link_km=LINK_KM):
    """Site = connected component of individuals sharing a locality name OR lying within link_km."""
    la, lo = np.radians(d.lat.values), np.radians(d.lon.values)
    h = (
        np.sin((la[:, None] - la[None, :]) / 2) ** 2
        + np.cos(la)[:, None] * np.cos(la)[None, :] * np.sin((lo[:, None] - lo[None, :]) / 2) ** 2
    )
    i, j = np.where(2.0 * 6371.0 * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0))) <= link_km)
    rows, cols = list(i), list(j)
    for _, idx in pd.Series(np.arange(len(d))).groupby(pd.factorize(d.locality.fillna("?"))[0]):
        v = idx.values
        if len(v) > 1:
            rows += list(v[:-1])
            cols += list(v[1:])
    A = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(d), len(d)))
    return connected_components(A, directed=False)[1]


def make_folds(d):
    """Build canonical site and publication folds for direct-dated individuals."""
    rng = np.random.default_rng(SITE_SPLIT_SEED)
    site = site_groups(d)
    site_fold = pd.Series(site, index=d.index).map(dict(enumerate(rng.integers(0, N_FOLDS, site.max() + 1))))

    pub = pd.Series(publications(d.gid.values), index=d.index)
    counts = pub.value_counts()
    order = list(counts.index)
    np.random.default_rng(STUDY_SPLIT_SEED).shuffle(order)
    load_, pfold = np.zeros(N_FOLDS), {}
    for p in sorted(order, key=lambda x: -counts[x]):
        f = int(np.argmin(load_))
        pfold[p] = f
        load_[f] += counts[p]

    return pd.DataFrame({
        "gid": d.gid.values,
        "site_fold": site_fold.values.astype(int),
        "study_fold": pub.map(pfold).values.astype(int),
        "pub": pub.values,
        "site": site,
    })


def load_folds():
    return pd.read_csv(FOLDS_PATH)


def attach_folds(d):
    f = load_folds().set_index("gid")
    d = d.copy()
    for c in ("site_fold", "study_fold", "pub", "site"):
        d[c] = d.gid.map(f[c]).values
    if d.site_fold.isna().any():
        raise ValueError("individuals missing from data/splits/folds.csv: rerun pipeline/03_splits.py")
    d["site_fold"] = d.site_fold.astype(int)
    d["study_fold"] = d.study_fold.astype(int)
    return d


def site_splits(d):
    return [(d[d.site_fold != k], d[d.site_fold == k]) for k in range(N_FOLDS)]


def study_splits(d):
    return [(d[d.study_fold != k], d[d.study_fold == k]) for k in range(N_FOLDS)]


def block_split(d):
    blk = d.date.between(*BLOCK)
    return d[~blk], d[blk]
