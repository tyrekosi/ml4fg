"""Step 02: Compute present-day West Eurasian PCA basis, lsqproject ancient PCs, and 4-source NNLS proportions.

Outputs:
  data/processed/features.parquet  PC1-10, 4-source ancestry proportions, n_obs_snps
  data/processed/pca_basis.npz     PCA loadings and allele frequencies for projecting new genomes
  results/refgroups.csv            reference source counts and date ranges (Table B1)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from gpbayes.config import ANCESTRY_SOURCES, N_PC
from gpbayes.genotypes import read_tgeno
from gpbayes.paths import FEATURES_PATH, PCA_BASIS_PATH, RESULTS_DIR, SAMPLES_PATH, SNP_PATH


def write_refgroups(s: pd.DataFrame) -> None:
    rows = []
    for name, groups in ANCESTRY_SOURCES.items():
        sub = s[s.group.isin(groups)]
        rows.append(dict(
            source=name,
            groups=";".join(groups),
            n=len(sub),
            date_min=float(sub.date.min()),
            date_max=float(sub.date.max()),
        ))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "refgroups.csv", index=False)


def main() -> None:
    s = pd.read_parquet(SAMPLES_PATH).reset_index(drop=True)
    write_refgroups(s)

    snp = pd.read_csv(SNP_PATH, sep=r"\s+", header=None, names=["id", "chr", "cm", "bp", "a1", "a2"])
    print("reading genotypes for", len(s), "individuals ...", flush=True)
    G = read_tgeno(s.row.values)

    is_mod = (s.set == "modern").values
    Gm = G[is_mod].astype(np.float32)
    Gm[Gm == 3] = np.nan
    p = np.nanmean(Gm, 0) / 2.0
    call = np.mean(~np.isnan(Gm), 0)
    keep = (
        snp.chr.astype(str).isin([str(i) for i in range(1, 23)]).values
        & (np.minimum(p, 1.0 - p) >= 0.05)
        & (call >= 0.9)
    )
    print("SNPs kept:", int(keep.sum()), "of", len(keep), flush=True)
    G, p, Gm = G[:, keep], p[keep], Gm[:, keep]
    sd = np.sqrt(2.0 * p * (1.0 - p))

    Xm = np.nan_to_num((Gm - 2.0 * p) / sd).astype(np.float32)
    lam, U = np.linalg.eigh(Xm @ Xm.T)
    idx = np.argsort(lam)[::-1][:N_PC]
    lam, U = lam[idx], U[:, idx]
    V = (Xm.T @ U) / np.sqrt(lam)

    ks = snp[keep]
    np.savez_compressed(
        PCA_BASIS_PATH,
        V=V.astype(np.float32),
        p=p,
        sd=sd,
        lam=lam,
        snp_id=np.array(ks.id.tolist(), dtype="U"),
        chr=np.array(ks.chr.astype(str).tolist(), dtype="U"),
        bp=ks.bp.values,
        a1=np.array(ks.a1.tolist(), dtype="U"),
        a2=np.array(ks.a2.tolist(), dtype="U"),
    )

    P = []
    for name, groups in ANCESTRY_SOURCES.items():
        sel = s.group.isin(groups).values
        Gs = G[sel].astype(np.float32)
        Gs[Gs == 3] = np.nan
        P.append(np.nan_to_num(np.nanmean(Gs, 0) / 2.0, nan=0.5))
        print(f"source {name}: n={int(sel.sum())}")
    P = np.stack(P, 1).astype(np.float32)

    K, S = V.shape[1], P.shape[1]
    VV = np.einsum("mk,ml->mkl", V, V).reshape(len(p), -1)
    PP = np.einsum("mk,ml->mkl", P, P).reshape(len(p), -1)
    pcs = np.zeros((len(s), K))
    q = np.zeros((len(s), S))
    nobs = np.zeros(len(s), int)
    for i0 in range(0, len(s), 500):
        g = G[i0:i0 + 500].astype(np.float32)
        M = (g != 3).astype(np.float32)
        g[g == 3] = 0
        X = (g - 2.0 * p) / sd * M
        A = (M @ VV).reshape(-1, K, K)
        pcs[i0:i0 + 500] = np.linalg.solve(A, (X @ V)[..., None])[..., 0]
        AP = (M @ PP).reshape(-1, S, S)
        bP = (g / 2.0 * M) @ P
        for j in range(len(g)):
            L = np.linalg.cholesky(AP[j] + 1e-6 * np.eye(S))
            Aj = np.vstack([L.T, 1e3 * np.ones(S)])
            bj = np.concatenate([np.linalg.solve(L, bP[j]), [1e3]])
            q[i0 + j] = nnls(Aj, bj)[0]
        nobs[i0:i0 + 500] = M.sum(1)
        print(f"  projected {min(i0 + 500, len(s))}/{len(s)}", flush=True)
    q = q / q.sum(1, keepdims=True)

    f = s[["gid"]].copy()
    for k in range(K):
        f[f"PC{k + 1}"] = pcs[:, k]
    for j, name in enumerate(ANCESTRY_SOURCES):
        f[f"q_{name}"] = q[:, j]
    f["n_obs_snps"] = nobs
    f.to_parquet(FEATURES_PATH)


if __name__ == "__main__":
    main()
