"""Project genotypes onto the saved present-day West Eurasian PCA basis (smartpca lsqproject)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .genotypes import read_tgeno
from .paths import PCA_BASIS_PATH, SNP_PATH

METHODS = {
    "lsq": "least squares over observed SNPs (smartpca lsqproject; used in the report)",
    "impute": "fill missing SNPs with population mean, then apply loadings",
    "lsq_norm": "least squares, then rescale each PC to training SD (requires batch >= 2)",
}


def load_basis():
    z = np.load(PCA_BASIS_PATH)
    return {k: z[k] for k in z.files}


def aadr_columns(B):
    ids = pd.read_csv(SNP_PATH, sep=r"\s+", header=None, usecols=[0]).iloc[:, 0].tolist()
    pos = {s: i for i, s in enumerate(ids)}
    return np.array([pos[s] for s in B["snp_id"]])


def project(g, B, chunk=500, method="lsq", ref_sd=None):
    if method not in METHODS:
        raise ValueError(f"method must be one of {sorted(METHODS)}, got {method!r}")
    V, p, sd = B["V"], B["p"], B["sd"]
    K = V.shape[1]
    VV = np.einsum("mk,ml->mkl", V, V).reshape(len(p), -1)
    out, nobs = np.zeros((len(g), K)), np.zeros(len(g), int)
    for i in range(0, len(g), chunk):
        x = np.asarray(g[i:i + chunk], np.float32)
        M = (~np.isnan(x)).astype(np.float32)
        X = np.nan_to_num((x - 2 * p) / sd) * M
        if method == "impute":
            out[i:i + chunk] = X @ V
        else:
            A = (M @ VV).reshape(-1, K, K)
            out[i:i + chunk] = np.linalg.solve(A, (X @ V)[..., None])[..., 0]
        nobs[i:i + chunk] = M.sum(1)
    if method == "lsq_norm":
        if ref_sd is None:
            raise ValueError("lsq_norm needs ref_sd")
        if len(out) < 2:
            raise ValueError("lsq_norm needs >= 2 individuals; use method='lsq' for a single subject")
        r = np.asarray(ref_sd, float)
        j = len(r)
        out[:, :j] = out[:, :j] / out[:, :j].std(0, keepdims=True) * r
    return out, nobs


def project_aadr_rows(rows, B=None, method="lsq", ref_sd=None, keep_snps=None):
    B = B or load_basis()
    g = read_tgeno(np.asarray(rows))[:, aadr_columns(B)].astype(np.float32)
    g[g == 3] = np.nan
    if keep_snps is not None:
        g[:, ~np.asarray(keep_snps, bool)] = np.nan
    return project(g, B, method=method, ref_sd=ref_sd)
