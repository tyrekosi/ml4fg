"""Check that the web explorer reproduces the report's held-out posteriors.

Reads the files the page ships (docs/data), repeats the page's arithmetic in numpy (bilinear in space,
Catmull-Rom in time from the 250-year field nodes to the 50-year date grid, spatial prior from the other
folds' genomes), and compares each genome's posterior median and 90% interval with
results/oof_predictions.parquet ("GP-Bayes, spatial prior"), the numbers the report scores.
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

from gpbayes.paths import DOCS_DIR, RESULTS_DIR
from gpbayes.priors import spatial_log_prior

COL = "GP-Bayes, spatial prior"


def load_fold(meta, k):
    nla, nlo, nt, npc = meta["shape"]
    n = nla * nlo * nt * npc
    q = np.fromfile(DOCS_DIR / "data" / f"field_fold{k}.bin", dtype="<i2").astype(np.float64) + 32767.0
    f = meta["folds"][k]
    mean = (f["mean_q"][0] + f["mean_q"][1] * q[:n]).reshape(nla, nlo, nt, npc)
    sd = (f["sd_q"][0] + f["sd_q"][1] * q[n:2 * n]).reshape(nla, nlo, nt, npc)
    return mean, sd


def time_weights(t_nodes, grid):
    """Catmull-Rom weights mapping values at the field's time nodes onto the date grid (same as the page)."""
    nt, step = len(t_nodes), t_nodes[1] - t_nodes[0]
    W = np.zeros((len(grid), nt))
    for g, tv in enumerate(grid):
        u = (tv - t_nodes[0]) / step
        i = min(int(np.floor(u)), nt - 2)
        s = u - i
        w = [(-s ** 3 + 2 * s ** 2 - s) / 2, (3 * s ** 3 - 5 * s ** 2 + 2) / 2,
             (-3 * s ** 3 + 4 * s ** 2 + s) / 2, (s ** 3 - s ** 2) / 2]
        for o, wv in zip((-1, 0, 1, 2), w):
            W[g, min(max(i + o, 0), nt - 1)] += wv
    return W


def main() -> None:
    meta = json.loads((DOCS_DIR / "data" / "meta.json").read_text())
    rows = json.loads((DOCS_DIR / "data" / "samples.json").read_text())
    lat0, lon0 = meta["lat"][0], meta["lon"][0]
    grid = np.array(meta["prior"]["grid"])
    W = time_weights(np.array(meta["t"]), grid)
    pr = meta["prior"]
    S = pd.DataFrame(rows, columns=["gid", "group", "loc", "country", "region", "lat", "lon", "date",
                                    "PC1", "PC2", "PC3", "PC4", "PC5", "fold"])
    G = len(grid)
    exact = np.fromfile(DOCS_DIR / "data" / "loglik.bin", dtype="<i2").reshape(len(S), G) / 32767.0 * meta["loglik_floor"]
    out, out_exact = [], []
    for k in sorted(S.fold[S.date.notna()].unique()):   # dated genomes only; extra genomes have no date to check
        mean, sd = load_fold(meta, k)
        train = S.loc[(S.fold != k) & S.date.notna(), ["lat", "lon", "date"]].values.astype(float)
        for idx, r in S[S.fold == k].iterrows():
            fi, fj = r.lat - lat0, r.lon - lon0
            i0, j0 = min(int(fi), mean.shape[0] - 2), min(int(fj), mean.shape[1] - 2)
            wi, wj = fi - i0, fj - j0
            mu = sum(w * mean[i0 + a, j0 + b] for a, b, w in
                     ((0, 0, (1 - wi) * (1 - wj)), (0, 1, (1 - wi) * wj), (1, 0, wi * (1 - wj)), (1, 1, wi * wj)))
            sg = sum(w * sd[i0 + a, j0 + b] for a, b, w in
                     ((0, 0, (1 - wi) * (1 - wj)), (0, 1, (1 - wi) * wj), (1, 0, wi * (1 - wj)), (1, 1, wi * wj)))
            mu_g, sd_g = W @ mu, np.maximum(W @ sg, 1e-3)
            y = np.array([r.PC1, r.PC2, r.PC3, r.PC4, r.PC5])
            ll = (-0.5 * ((y - mu_g) / sd_g) ** 2 - np.log(sd_g)).sum(1)
            lp = spatial_log_prior(train, r.lat, r.lon, grid, pr["bw_km"], pr["bw_t"], pr["floor"])
            p = np.exp(ll + lp - (ll + lp).max())
            c = np.cumsum(p / p.sum())
            out.append((r.gid, *(grid[np.argmax(c >= q)] for q in (0.5, 0.05, 0.95))))
            pe = np.exp(exact[idx] + lp - (exact[idx] + lp).max())
            ce = np.cumsum(pe / pe.sum())
            out_exact.append((r.gid, *(grid[np.argmax(ce >= q)] for q in (0.5, 0.05, 0.95))))
    oof = pd.read_parquet(RESULTS_DIR / "oof_predictions.parquet")[["gid", "date", COL, f"{COL}|lo", f"{COL}|hi"]]
    for label, rows_ in (("at true findspot (loglik.bin, steps 1-4)", out_exact), ("from the grid (pin moved, step 5)", out)):
        print(f"\n== {label}")
        report(pd.DataFrame(rows_, columns=["gid", "med", "lo", "hi"]).merge(oof, on="gid"), meta)


def report(m, meta):
    d = (m.med - m[COL]).abs()
    print(f"genomes compared: {len(m)}")
    print(f"|web median - report median|: median {d.median():.0f} y, 95th pct {d.quantile(.95):.0f} y, max {d.max():.0f} y")
    print(f"MAE vs true date: web {np.abs(m.med - m.date).mean():.0f} y, report {np.abs(m[COL] - m.date).mean():.0f} y")
    cov_w = ((m.date >= m.lo) & (m.date <= m.hi)).mean()
    cov_r = ((m.date >= m[f'{COL}|lo']) & (m.date <= m[f'{COL}|hi'])).mean()
    print(f"90% interval coverage: web {cov_w:.1%}, report {cov_r:.1%}")
    for g in [f["gid"] for f in meta["featured"]]:
        a = m[m.gid == g].iloc[0]
        print(f"  {g:13s} web {a.med:5.0f} [{a.lo:.0f}-{a.hi:.0f}]  report {a[COL]:5.0f} "
              f"[{a[f'{COL}|lo']:.0f}-{a[f'{COL}|hi']:.0f}]  true {a.date:.0f}")


if __name__ == "__main__":
    main()
