"""Project the genomes east of the report's study box onto the report's own PCA basis. Analysis only.

    python studies/data_expansion/extend_box.py [east_lon]        default 90

The report's box is lat 25-72 N, lon 20 W-60 E, which cuts off Central Asia and the Kazakh/Siberian steppe --
including Sintashta at 61 E, a source population for the steppe ancestry the model already fits. This applies
pipeline/01_data.py's filter cascade unchanged except for the eastern bound, keeps only genomes the report
does not already have, and projects them onto the saved basis in data/processed/pca_basis.npz with the same
lsqproject used for every other genome, so the coordinates are directly comparable.

Writes results/studies/data_expansion/extension_<east_lon>E.parquet (samples and features in one frame).
Nothing in data/processed/ is touched.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipeline"))
from gpbayes.config import (ANCESTRY_SOURCES, DATE_BOUNDS_BP, LAT_BOUNDS, LON_BOUNDS,  # noqa: E402
                            MIN_SNPS_ANCIENT, N_PC)
from gpbayes.genotypes import read_tgeno  # noqa: E402
from gpbayes.paths import RESULTS_DIR, SAMPLES_PATH  # noqa: E402
from gpbayes.project import aadr_columns, load_basis, project  # noqa: E402

# pipeline/01_data.py is not an importable module name, so load it by path and reuse its cascade verbatim
_spec = importlib.util.spec_from_file_location("step01", ROOT / "pipeline" / "01_data.py")
step01 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step01)

OUT = RESULTS_DIR / "studies" / "data_expansion"


def main(east: float = 90.0) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    have = set(pd.read_parquet(SAMPLES_PATH).gid)

    d = step01.load_anno()
    anc = d[~d.is_modern & (d.date > 0)].drop_duplicates("iid")
    wide = anc.lat.between(*LAT_BOUNDS) & anc.lon.between(LON_BOUNDS[0], east)
    sel = anc[wide & anc.date.between(*DATE_BOUNDS_BP) & anc.assess_pass & ~anc.bad_group
              & (anc.snps >= MIN_SNPS_ANCIENT)]
    sel = step01.drop_relatives(sel)
    new = sel[~sel.gid.isin(have)].sort_values("gid").reset_index(drop=True)
    print(f"east bound {LON_BOUNDS[1]:.0f}E -> {east:.0f}E")
    print(f"  passing the pipeline's cascade: {len(sel):,}")
    print(f"  not already in the report:      {len(new):,}"
          f"  ({int(new.is_direct.sum()):,} radiocarbon, {int(new.is_context.sum()):,} contextual)\n")
    if not len(new):
        return

    B = load_basis()
    cols = aadr_columns(B)
    print(f"reading genotypes for {len(new):,} individuals at {len(cols):,} basis SNPs ...", flush=True)
    G = read_tgeno(new.row.to_numpy(dtype=np.int64))[:, cols].astype(np.float32)
    G[G == 3] = np.nan

    pcs, nobs = project(G, B, method="lsq")
    print(f"projected; median SNPs observed per genome: {np.median(nobs):,.0f}", flush=True)

    # same four-source NNLS as pipeline/02, against the report's own source individuals
    s = pd.read_parquet(SAMPLES_PATH)
    P = []
    for name, groups in ANCESTRY_SOURCES.items():
        src = s[s.group.isin(groups)]
        Gs = read_tgeno(src.row.to_numpy(dtype=np.int64))[:, cols].astype(np.float32)
        Gs[Gs == 3] = np.nan
        P.append(np.nan_to_num(np.nanmean(Gs, 0) / 2.0, nan=0.5))
        print(f"  source {name}: n={len(src)}", flush=True)
    P = np.stack(P, 1).astype(np.float32)

    S = P.shape[1]
    PP = np.einsum("mk,ml->mkl", P, P).reshape(P.shape[0], -1)
    q = np.zeros((len(new), S))
    g0 = np.nan_to_num(G, nan=0.0)
    M = (~np.isnan(G)).astype(np.float32)
    for i0 in range(0, len(new), 500):
        AP = (M[i0:i0 + 500] @ PP).reshape(-1, S, S)
        bP = (g0[i0:i0 + 500] / 2.0 * M[i0:i0 + 500]) @ P
        for j in range(len(AP)):
            L = np.linalg.cholesky(AP[j] + 1e-6 * np.eye(S))
            q[i0 + j] = nnls(np.vstack([L.T, 1e3 * np.ones(S)]),
                             np.concatenate([np.linalg.solve(L, bP[j]), [1e3]]))[0]
    q /= q.sum(1, keepdims=True)

    out = new[["gid", "iid", "method", "date", "date_sd", "group", "locality", "country",
               "lat", "lon", "dtype", "snps", "row"]].copy()
    # AADR method strings are not all left-trimmed, and "Known:" dates (a recorded death date, a dated
    # battle) are more precise than radiocarbon, so classify on the stripped string rather than is_direct.
    meth = new.method.fillna("").str.strip()
    out["set"] = np.where(meth.str.startswith(("Direct", "Known")), "direct", "context")
    for k in range(N_PC):
        out[f"PC{k + 1}"] = pcs[:, k]
    for j, name in enumerate(ANCESTRY_SOURCES):
        out[f"q_{name}"] = q[:, j]
    out["n_obs_snps"] = nobs
    f = OUT / f"extension_{int(east)}E.parquet"
    out.to_parquet(f)
    print(f"\nwrote {len(out):,} genomes to {f}")
    print(out.groupby([out.set, out.country]).size().sort_values(ascending=False).head(12).to_string())


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 90.0)
