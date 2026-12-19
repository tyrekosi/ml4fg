"""Rebuild the PCA basis and ancestry features on the 1240K panel. Analysis only.

    python studies/panel_1240k/rebuild_pcs.py

Why this is a study and not a pipeline change: the report's basis is 2,014 present-day West Eurasians typed on
the Human Origins *array*, and the array only measures HO positions, so only 249 of those genomes exist in the
1240K capture. The basis cannot simply be carried over. Instead this builds a basis from the present-day
West Eurasians the 1240K panel does have -- shotgun-sequenced, so diploid and free of array ascertainment, but
fewer individuals and fewer populations -- and re-derives everything downstream on identical individuals, so the
two can be compared like for like.

Steps (mirroring pipeline/02_features.py):
  basis       present-day, in the West Eurasian box, QC pass, present in 1240K
  SNPs        autosomes, MAF >= 0.05 and call rate >= 0.9 in the basis
  PCs         eigendecomposition of the basis, then least-squares projection of every dated genome
  ancestry    four-source NNLS against the report's own source individuals

Writes results/studies/panel_1240k/features_1240k.parquet (same columns as data/processed/features.parquet)
and basis_1240k.csv, leaving the report's own files untouched.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "studies" / "qpadm"))
import config as Q  # noqa: E402
from extract import part, read_panel  # noqa: E402

from gpbayes.config import (ANCESTRY_SOURCES, BAD_GROUP_RE, LAT_BOUNDS, LON_BOUNDS,  # noqa: E402
                            N_PC, PASS_ASSESSMENTS)
from gpbayes.paths import RESULTS_DIR, SAMPLES_PATH  # noqa: E402

OUT = RESULTS_DIR / "studies" / "panel_1240k"
PANEL = Q.PANELS["1240K"]
CHUNK = 250


def panel_index() -> dict[str, int]:
    ind = pd.read_csv(part(PANEL["prefix"], ".ind"), sep=r"\s+", header=None, usecols=[0], names=["gid"], dtype=str)
    return {g: i for i, g in enumerate(ind.gid)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    row = panel_index()

    a = pd.read_csv(PANEL["anno"], sep="\t", dtype=str, low_memory=False)
    d = a.iloc[:, [0, 9, 14, 17, 18, 21, 47]].copy()
    d.columns = ["gid", "method", "group", "lat", "lon", "dtype", "assess"]
    for c in ("lat", "lon"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    basis = d[d.method.str.startswith("Modern", na=False) & d.gid.isin(row)
              & d.lat.between(*LAT_BOUNDS) & d.lon.between(*LON_BOUNDS)
              & d.assess.str.strip().isin(PASS_ASSESSMENTS)
              & ~d.group.fillna("").str.contains(BAD_GROUP_RE)].drop_duplicates("gid")
    basis.to_csv(OUT / "basis_1240k.csv", index=False)
    print(f"basis: {len(basis)} present-day West Eurasians, {basis.group.nunique()} populations", flush=True)

    snp = pd.read_csv(part(PANEL["prefix"], ".snp"), sep=r"\s+", header=None,
                      names=["id", "chr", "cm", "bp", "a1", "a2"], dtype={"id": str, "chr": str, "a1": str, "a2": str})
    auto = snp.chr.isin([str(i) for i in range(1, 23)]).values

    Gm = read_panel(PANEL["prefix"], basis.gid.map(row).to_numpy(np.int64))[:, auto].astype(np.float32)
    Gm[Gm == 3] = np.nan
    p = np.nanmean(Gm, 0) / 2.0
    call = np.mean(~np.isnan(Gm), 0)
    keep = (np.minimum(p, 1.0 - p) >= 0.05) & (call >= 0.9)
    print(f"SNPs kept: {int(keep.sum()):,} of {int(auto.sum()):,} autosomal", flush=True)
    Gm, p = Gm[:, keep], p[keep]
    sd = np.sqrt(2.0 * p * (1.0 - p))

    Xm = np.nan_to_num((Gm - 2.0 * p) / sd).astype(np.float32)
    del Gm
    lam, U = np.linalg.eigh(Xm @ Xm.T)
    idx = np.argsort(lam)[::-1][:N_PC]
    lam, U = lam[idx], U[:, idx]
    V = ((Xm.T @ U) / np.sqrt(lam)).astype(np.float32)
    del Xm
    print(f"basis built; variance explained by PC1-{N_PC}: "
          f"{', '.join(f'{v:.1%}' for v in lam / lam.sum())}", flush=True)

    # the report's own source individuals, for an NNLS on the same people as the report
    s = pd.read_parquet(SAMPLES_PATH)
    P = []
    for name, groups in ANCESTRY_SOURCES.items():
        sel = s[s.group.isin(groups) & s.gid.isin(row)]
        Gs = read_panel(PANEL["prefix"], sel.gid.map(row).to_numpy(np.int64))[:, auto][:, keep].astype(np.float32)
        Gs[Gs == 3] = np.nan
        P.append(np.nan_to_num(np.nanmean(Gs, 0) / 2.0, nan=0.5))
        print(f"source {name}: n={len(sel)}", flush=True)
    P = np.stack(P, 1).astype(np.float32)

    tg = s[s.set == "direct"].reset_index(drop=True)
    K, S = V.shape[1], P.shape[1]
    VV = np.einsum("mk,ml->mkl", V, V).reshape(len(p), -1)
    PP = np.einsum("mk,ml->mkl", P, P).reshape(len(p), -1)
    pcs, q, nobs = np.zeros((len(tg), K)), np.zeros((len(tg), S)), np.zeros(len(tg), int)
    for i0 in range(0, len(tg), CHUNK):
        sl = tg.iloc[i0:i0 + CHUNK]
        g = read_panel(PANEL["prefix"], sl.gid.map(row).to_numpy(np.int64))[:, auto][:, keep].astype(np.float32)
        M = (g != 3).astype(np.float32)
        g[g == 3] = 0
        X = (g - 2.0 * p) / sd * M
        A = (M @ VV).reshape(-1, K, K)
        pcs[i0:i0 + len(sl)] = np.linalg.solve(A, (X @ V)[..., None])[..., 0]
        AP = (M @ PP).reshape(-1, S, S)
        bP = (g / 2.0 * M) @ P
        for j in range(len(sl)):
            L = np.linalg.cholesky(AP[j] + 1e-6 * np.eye(S))
            q[i0 + j] = nnls(np.vstack([L.T, 1e3 * np.ones(S)]),
                             np.concatenate([np.linalg.solve(L, bP[j]), [1e3]]))[0]
        nobs[i0:i0 + len(sl)] = M.sum(1)
        print(f"  projected {min(i0 + CHUNK, len(tg))}/{len(tg)}", flush=True)
    q /= q.sum(1, keepdims=True)

    f = tg[["gid"]].copy()
    for k in range(K):
        f[f"PC{k + 1}"] = pcs[:, k]
    for j, name in enumerate(ANCESTRY_SOURCES):
        f[f"q_{name}"] = q[:, j]
    f["n_obs_snps"] = nobs
    f.to_parquet(OUT / "features_1240k.parquet")
    print(f"\nwrote {len(f)} genomes to {OUT / 'features_1240k.parquet'}")
    print(f"median SNPs per genome: {np.median(nobs):,.0f} (HO panel: see data/processed/features.parquet)")


if __name__ == "__main__":
    main()
