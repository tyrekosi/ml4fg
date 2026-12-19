"""Export individuals, canonical folds, and grids in EPSG:3035 coordinates for run_mobest.R."""
from __future__ import annotations

import numpy as np
import pandas as pd

from gpbayes.config import GP_FEATS, GRID
from gpbayes.data import load_dataset
from gpbayes.paths import RESULTS_DIR
from gpbayes.splits import attach_folds

OUT = RESULTS_DIR / "mobest"


def search_grid(d, step=1.0, max_km=250.0):
    la, lo = np.meshgrid(np.arange(25.0, 72.0 + 1e-9, step), np.arange(-20.0, 60.0 + 1e-9, step), indexing="ij")
    la, lo = la.ravel(), lo.ravel()
    pts = np.radians(d[["lat", "lon"]].drop_duplicates().values)
    keep = np.zeros(len(la), bool)
    for i in range(0, len(la), 500):
        a, b = np.radians(la[i:i + 500])[:, None], np.radians(lo[i:i + 500])[:, None]
        h = np.sin((pts[None, :, 0] - a) / 2) ** 2 + np.cos(a) * np.cos(pts[None, :, 0]) * np.sin((pts[None, :, 1] - b) / 2) ** 2
        keep[i:i + 500] = (6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))).min(1) < max_km
    return la[keep], lo[keep]


def nearest_cell(glat, glon, lat, lon):
    a, b = np.radians(lat)[:, None], np.radians(lon)[:, None]
    ga, gb = np.radians(glat)[None, :], np.radians(glon)[None, :]
    h = np.sin((ga - a) / 2) ** 2 + np.cos(a) * np.cos(ga) * np.sin((gb - b) / 2) ** 2
    return np.argmin(h, axis=1)


def epsg3035(lat, lon):
    a, f = 6378137.0, 1.0 / 298.257222101
    e2 = f * (2.0 - f)
    e = np.sqrt(e2)
    q = lambda p: (1.0 - e2) * (
        np.sin(p) / (1.0 - e2 * np.sin(p) ** 2)
        - np.log((1.0 - e * np.sin(p)) / (1.0 + e * np.sin(p))) / (2.0 * e)
    )
    p0, l0 = np.radians(52.0), np.radians(10.0)
    p, l = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    qp = q(np.pi / 2.0)
    Rq = a * np.sqrt(qp / 2.0)
    b0, b = np.arcsin(q(p0) / qp), np.arcsin(q(p) / qp)
    D = a * np.cos(p0) / (np.sqrt(1.0 - e2 * np.sin(p0) ** 2) * Rq * np.cos(b0))
    B = Rq * np.sqrt(2.0 / (1.0 + np.sin(b0) * np.sin(b) + np.cos(b0) * np.cos(b) * np.cos(l - l0)))
    x = 4321000.0 + B * D * np.cos(b) * np.sin(l - l0)
    y = 3210000.0 + (B / D) * (np.cos(b0) * np.sin(b) - np.sin(b0) * np.cos(b) * np.cos(l - l0))
    return x, y


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d = load_dataset()
    d = attach_folds(d[d.set == "direct"].reset_index(drop=True))
    glat, glon = search_grid(d)
    gx, gy = epsg3035(glat, glon)
    pd.DataFrame(dict(cell=np.arange(1, len(glat) + 1), lat=glat, lon=glon, x=gx, y=gy)).to_csv(OUT / "grid.csv", index=False)

    x, y = epsg3035(d.lat.values, d.lon.values)
    out = pd.DataFrame(dict(
        id=np.arange(1, len(d) + 1),
        gid=d.gid,
        lat=d.lat,
        lon=d.lon,
        x=x,
        y=y,
        z=1950.0 - d.date.values,
        date_bp=d.date.values,
        site_fold=d.site_fold,
        rand_fold=np.random.default_rng(0).permutation(np.arange(len(d)) % 5),
        true_cell=nearest_cell(glat, glon, d.lat.values, d.lon.values) + 1,
    ))
    for feat in GP_FEATS:
        out[feat] = d[feat].values
    out.to_csv(OUT / "individuals.csv", index=False)
    pd.DataFrame(dict(bp=GRID)).to_csv(OUT / "time_grid.csv", index=False)
    print(f"wrote {len(out)} individuals to {OUT}")


if __name__ == "__main__":
    main()
