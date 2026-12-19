"""Score GP-Bayes with the independent p3k14c archaeological prior vs flat and AADR spatial KDE.

Outputs:
  results/studies/external_prior.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from gpbayes.config import GRID, PRIOR_BW_KM, PRIOR_BW_T, PRIOR_FLOOR
from gpbayes.data import load_dataset
from gpbayes.evaluate import load_arrays, score
from gpbayes.likelihoods import gaussian
from gpbayes.paths import P3K14C_SPD_PATH, STUDIES_RESULTS_DIR
from gpbayes.posterior import posterior, summarize
from gpbayes.splits import attach_folds, block_split, site_splits, study_splits


def haversine_km(te_lat, te_lon, c_lat, c_lon):
    dlat = np.radians(c_lat[None, :] - te_lat[:, None])
    dlon = np.radians(c_lon[None, :] - te_lon[:, None])
    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(np.radians(te_lat[:, None])) * np.cos(np.radians(c_lat[None, :])) * np.sin(dlon / 2) ** 2
    )
    return 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def external_prior(lat, lon, equalise_cells=False, bw_km=PRIOR_BW_KM, floor=PRIOR_FLOOR, bw_t=PRIOR_BW_T):
    z = np.load(P3K14C_SPD_PATH)
    spd = z["spd"].astype(float)
    if equalise_cells:
        s = spd.sum(1, keepdims=True)
        spd = np.where(s > 0, spd / np.maximum(s, 1e-300), 0.0)
    if bw_t:
        S = np.exp(-0.5 * ((GRID[:, None] - GRID[None, :]) / bw_t) ** 2)
        S /= S.sum(1, keepdims=True)
        spd = spd @ S
    km = haversine_km(np.asarray(lat, float), np.asarray(lon, float), z["lat"], z["lon"])
    W = np.exp(-0.5 * (km / bw_km) ** 2) + 1e-6
    P = W @ spd
    P = P / P.sum(1, keepdims=True) * (1.0 - floor) + floor / len(GRID)
    return np.log(P)


def aadr_prior(tr_df, te_df, bw_km=PRIOR_BW_KM, bw_t=PRIOR_BW_T, floor=PRIOR_FLOOR):
    K_t = np.exp(-0.5 * ((GRID[:, None] - tr_df.date.values[None, :]) / bw_t) ** 2)
    km = haversine_km(te_df.lat.values, te_df.lon.values, tr_df.lat.values, tr_df.lon.values)
    W = np.exp(-0.5 * (km / bw_km) ** 2) + 1e-6
    P = W @ K_t.T
    P = P / P.sum(1, keepdims=True) * (1.0 - floor) + floor / len(GRID)
    return np.log(P)


def build_priors(d, A, split):
    gid_pos = {g: i for i, g in enumerate(A["gid"])}
    splits = {"site": site_splits(d), "study": study_splits(d), "block": [block_split(d)]}[split]
    n, G = len(A["gid"]), len(GRID)

    pr = {"flat": None}
    m = np.empty((n, G))
    for tr, te in splits:
        m[np.array([gid_pos[g] for g in te.gid.values])] = aadr_prior(tr, te)
    pr["aadr_kde"] = m

    order = pd.DataFrame({"gid": A["gid"]}).merge(d[["gid", "lat", "lon"]], on="gid", how="left")
    for name, eq, bwt in (("p3k_raw", False, 0.0), ("p3k", False, 250.0), ("p3k_cell", True, 250.0)):
        pr[name] = external_prior(order.lat.values, order.lon.values, equalise_cells=eq, bw_t=bwt)
    for a in (0.5, 0.25):
        pr[f"p3k_t{a}"] = a * pr["p3k"]
    return pr


def main() -> None:
    STUDIES_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    d = load_dataset()
    d = attach_folds(d[d.set == "direct"].reset_index(drop=True))
    rows = []
    for split in ("site", "study", "block"):
        A = load_arrays(split)
        pr = build_priors(d, A, split)
        ll = gaussian(A["y"], A["mu"], A["sd"])
        for pname, lp in pr.items():
            s = summarize(posterior(ll, lp), A["date"])
            rows.append(dict(split=split, likelihood="gauss_naive", prior=pname, **score(s, A["date"])))
    df = pd.DataFrame(rows)
    df.to_csv(STUDIES_RESULTS_DIR / "external_prior.csv", index=False)
    print(df[df.split == "site"].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
