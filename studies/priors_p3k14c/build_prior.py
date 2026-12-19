"""Preprocess and IntCal20-calibrate 69,313 p3k14c excavation dates into a gridded SPD.

Outputs:
  data/processed/p3k14c_spd.npz
  results/studies/p3k14c_summary.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from gpbayes.config import GRID, LAT_BOUNDS, LON_BOUNDS
from gpbayes.paths import EXTERNAL_DIR, P3K14C_SPD_PATH, PROCESSED_DIR, STUDIES_RESULTS_DIR

CELL = 0.25
MAX_ERR = 200.0
MARINE = r"shell|marine|mollus|fish|whale|seal\b|walrus|cetacean|otolith"
WIDE = np.arange(0.0, 15_001.0, 50.0)
GI = int(np.searchsorted(WIDE, GRID[0]))
GJ = GI + len(GRID)


def load_curve():
    c = pd.read_csv(
        EXTERNAL_DIR / "intcal20.14c", comment="#", header=None,
        names=["calbp", "c14", "err", "d14c", "sigma"],
    ).sort_values("calbp").reset_index(drop=True)
    return np.interp(WIDE, c.calbp.values, c.c14.values), np.interp(WIDE, c.calbp.values, c.err.values)


def calibrate(age, err, mu, tau):
    v = err[:, None] ** 2 + tau[None, :] ** 2
    z = (age[:, None] - mu[None, :]) ** 2 / v
    d = np.exp(-0.5 * (z - z.min(1, keepdims=True))) / np.sqrt(v)
    s = d.sum(1, keepdims=True)
    d = np.where(s > 0, d / np.maximum(s, 1e-300), 0.0)
    return d[:, GI:GJ]


def write_summary_from_npz() -> None:
    STUDIES_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    z = np.load(P3K14C_SPD_PATH)
    pd.DataFrame([
        ("n_dates", int(z["counts"].sum())),
        ("n_cells", len(z["lat"])),
    ], columns=["key", "value"]).to_csv(STUDIES_RESULTS_DIR / "p3k14c_summary.csv", index=False)


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(EXTERNAL_DIR / "p3k14c_data.csv", low_memory=False)
    d = raw.copy()
    for c in ("Lat", "Long", "Age", "Error"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["Lat", "Long", "Age", "Error"])
    d = d[d.Lat.between(*LAT_BOUNDS) & d.Long.between(*LON_BOUNDS)]
    d = d[d.Age.between(0, 12_000)]
    d["_lab"] = d.LabID.astype(str).str.strip().str.upper()
    d = d[d._lab.ne("") & d._lab.ne("NA")].drop_duplicates("_lab")
    d = d[~d.Material.astype(str).str.lower().str.contains(MARINE, regex=True, na=False)]
    d = d[d.Error.le(MAX_ERR) & d.Error.gt(0)].reset_index(drop=True)

    mu, tau = load_curve()
    d["clat"] = np.floor(d.Lat / CELL) * CELL + CELL / 2.0
    d["clon"] = np.floor(d.Long / CELL) * CELL + CELL / 2.0
    cells = d.groupby(["clat", "clon"], sort=True)
    clat, clon, counts, spds = [], [], [], []
    for (la, lo), g in cells:
        cal = calibrate(g.Age.values, g.Error.values, mu, tau)
        mass = cal.sum(1)
        keep = mass > 0.05
        if not keep.any():
            continue
        clat.append(la)
        clon.append(lo)
        counts.append(int(keep.sum()))
        spds.append(cal[keep].sum(0))

    np.savez_compressed(
        P3K14C_SPD_PATH,
        lat=np.array(clat),
        lon=np.array(clon),
        spd=np.stack(spds),
        counts=np.array(counts, dtype=float),
        grid=GRID,
    )
    write_summary_from_npz()
    print(f"wrote {P3K14C_SPD_PATH}: {sum(counts):,} dates across {len(clat):,} cells")


if __name__ == "__main__":
    main()
