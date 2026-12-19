"""Build the static GitHub Pages explorer data from the pipeline's exported field grid.

Reads:
  results/web/field_grid.npz   (41 lat x 76 lon x 41 t x 5 PCs; produced by pipeline/06_harder_splits.py)
  results/web/samples.parquet  (direct-dated individuals with PC1-5, findspot, true date)

Writes:
  docs/data/meta.json          grid axes, quantization scales, featured presets, dataset counts
  docs/data/field.bin          packed little-endian Int16 [mean, sd, log_prior]
  docs/data/samples.json       compact array of all 4,238 directly dated individuals
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

from gpbayes.config import GP_FEATS, PRIOR_BW_KM, PRIOR_BW_T, PRIOR_FLOOR
from gpbayes.paths import DOCS_DIR, FOLDS_PATH, WEB_RESULTS_DIR
from gpbayes.priors import spatial_log_prior

FEATURED = [
    ("VERT031.SG", "Trypillia (Ukraine · 5,646 BP)"),
    ("I22232.AG", "Punic Motya (Sicily · 2,403 BP)"),
    ("Loschbour.DG", "Loschbour WHG (Luxembourg · 8,025 BP)"),
    ("Asp6.SG", "LBK Farmer (Austria · 7,528 BP)"),
    ("I6729.SG", "Samara Yamnaya (Russia · 5,021 BP)"),
    ("I3255.SG", "England Bell Beaker (UK · 3,994 BP)"),
]


def _quantize_i16(arr: np.ndarray) -> tuple[np.ndarray, float, float]:
    lo = float(np.nanmin(arr))
    hi = float(np.nanmax(arr))
    scale = (hi - lo) / 65534.0 if hi > lo else 1.0
    q = np.round((arr - lo) / scale - 32767.0).clip(-32767, 32767).astype("<i2")
    return q, lo, scale


def main() -> None:
    out_dir = DOCS_DIR / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    z = np.load(WEB_RESULTS_DIR / "field_grid.npz", allow_pickle=True)
    lat = z["lat"].astype(float)
    lon = z["lon"].astype(float)
    t = z["t"].astype(float)
    mean = z["mean"].astype(np.float32)  # (nlat, nlon, nt, 5)
    sd = z["sd"].astype(np.float32)      # (nlat, nlon, nt, 5)
    kernel = str(z["kernel"])

    samples = pd.read_parquet(WEB_RESULTS_DIR / "samples.parquet")
    dr = samples[samples["set"] == "direct"].reset_index(drop=True)
    n_sites = int(pd.read_csv(FOLDS_PATH)["site"].nunique())

    # Precompute spatial log-prior on the exact same (lat, lon, t) grid
    train = dr[["lat", "lon", "date"]].values.astype(float)
    lp_grid = np.empty((len(lat), len(lon), len(t)), dtype=np.float32)
    for i, la in enumerate(lat):
        for j, lo in enumerate(lon):
            lp_grid[i, j] = spatial_log_prior(
                train, la, lo, t, bw_km=PRIOR_BW_KM, bw_t=PRIOR_BW_T, floor=PRIOR_FLOOR
            )

    q_mean, mean_lo, mean_scale = _quantize_i16(mean)
    q_sd, sd_lo, sd_scale = _quantize_i16(sd)
    q_lp, lp_lo, lp_scale = _quantize_i16(lp_grid)

    with open(out_dir / "field.bin", "wb") as fh:
        fh.write(q_mean.tobytes())
        fh.write(q_sd.tobytes())
        fh.write(q_lp.tobytes())

    # Compact site coordinates for map backdrop (deduplicated ~0.1 deg)
    sites_xy = (
        dr[["lat", "lon"]]
        .round(2)
        .drop_duplicates()
        .values.tolist()
    )

    meta = dict(
        lat=lat.tolist(),
        lon=lon.tolist(),
        t=t.tolist(),
        n_pcs=len(GP_FEATS),
        shape=list(mean.shape),
        mean_q=[mean_lo, mean_scale],
        sd_q=[sd_lo, sd_scale],
        lp_q=[lp_lo, lp_scale],
        kernel=kernel,
        n_direct=len(dr),
        n_sites=n_sites,
        featured=[{"gid": g, "label": lbl} for g, lbl in FEATURED if g in set(dr.gid)],
        sites=sites_xy,
    )
    (out_dir / "meta.json").write_text(json.dumps(meta, separators=(",", ":")))

    # Compact per-sample table: [gid, group, locality, country, region, lat, lon, date, pc1..pc5]
    rows = []
    for r in dr.itertuples(index=False):
        rows.append([
            r.gid,
            str(r.group) if pd.notna(r.group) else "",
            str(r.locality) if pd.notna(r.locality) else "",
            str(r.country) if pd.notna(r.country) else "",
            str(r.region) if pd.notna(r.region) else "",
            round(float(r.lat), 3),
            round(float(r.lon), 3),
            round(float(r.date), 1),
            *[round(float(getattr(r, f)), 3) for f in GP_FEATS],
        ])
    (out_dir / "samples.json").write_text(json.dumps(rows, separators=(",", ":")))

    sz_bin = (out_dir / "field.bin").stat().st_size / 1e6
    sz_smp = (out_dir / "samples.json").stat().st_size / 1e6
    print(f"built static explorer data in {out_dir}: field.bin={sz_bin:.2f} MB, samples.json={sz_smp:.2f} MB ({len(rows)} samples)")


if __name__ == "__main__":
    main()
