"""Build the static GitHub Pages explorer data from the pipeline's exported field grid.

Reads:
  results/web/field_fold{k}.npz  held-out field per site fold (41 lat x 76 lon x 41 t x 5 PCs; interface/export_fields.py)
  results/web/samples.parquet    direct-dated individuals with PC1-5, findspot, true date (pipeline/06_harder_splits.py)

Writes:
  docs/data/meta.json            grid axes, per-fold quantization, prior settings, featured genomes, findspots
  docs/data/field_fold{k}.bin    packed little-endian Int16 [mean, sd] for fold k
  docs/data/loglik.bin           Int16 exact held-out log-likelihood at each true findspot (4,238 x 201 dates)
  docs/data/samples.json         compact array of all 4,238 directly dated individuals, with site fold
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

from gpbayes.config import GP_FEATS, GRID, PRIOR_BW_KM, PRIOR_BW_T, PRIOR_FLOOR
from gpbayes.paths import DOCS_DIR, WEB_RESULTS_DIR
from gpbayes.splits import N_FOLDS, attach_folds

LL_FLOOR = 80.0  # log-likelihood units below each genome's best date; exp(-80) is zero for display and summaries

# Genomes offered as starting points: (id, short name, findspot label, second place for step 5).
FEATURED = [
    ("I22232.AG", "Punic Motya", "Motya, Sicily", ("Prague", 50.08, 14.42)),
    ("VERT031.SG", "Trypillia", "Verteba Cave, Ukraine", ("Sicily", 37.54, 12.26)),
    ("Loschbour.DG", "Loschbour hunter-gatherer", "Luxembourg", ("Anatolia", 38.5, 33.0)),
    ("Asp6.SG", "LBK farmer", "Asparn, Austria", ("Britain", 52.17, 0.11)),
    ("I6729.SG", "Yamnaya herder", "Samara, Russia", ("Prague", 50.08, 14.42)),
    ("I3255.SG", "Bell Beaker", "England", ("Iberia", 40.0, -4.0)),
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

    samples = pd.read_parquet(WEB_RESULTS_DIR / "samples.parquet")
    dr = attach_folds(samples[samples["set"] == "direct"].reset_index(drop=True))
    n_sites = int(dr["site"].nunique())

    # One held-out field per site fold (interface/export_fields.py). Each is packed as Int16
    # [mean, sd] with its own quantization range; the page loads only the fold it needs.
    folds, loglik = [], {}
    for k in range(N_FOLDS):
        z = np.load(WEB_RESULTS_DIR / f"field_fold{k}.npz", allow_pickle=True)
        loglik.update(zip(z["gid"], z["loglik"]))
        lat, lon, t = (z[a].astype(float) for a in ("lat", "lon", "t"))
        mean, sd = z["mean"].astype(np.float32), z["sd"].astype(np.float32)
        q_mean, mean_lo, mean_scale = _quantize_i16(mean)
        q_sd, sd_lo, sd_scale = _quantize_i16(sd)
        with open(out_dir / f"field_fold{k}.bin", "wb") as fh:
            fh.write(q_mean.tobytes())
            fh.write(q_sd.tobytes())
        folds.append(dict(mean_q=[mean_lo, mean_scale], sd_q=[sd_lo, sd_scale], kernel=str(z["kernel"])))

    # Exact held-out log-likelihood at each true findspot on the 50-year grid, in samples.json order:
    # shifted so each row's maximum is 0, clipped at -LL_FLOOR, packed as Int16.
    ll = np.stack([loglik[g] for g in dr.gid]).astype(np.float64)
    ll = np.clip(ll - ll.max(1, keepdims=True), -LL_FLOOR, 0.0)
    q_ll = np.round(ll / LL_FLOOR * 32767.0).astype("<i2")
    (out_dir / "loglik.bin").write_bytes(q_ll.tobytes())

    # Findspots for the map backdrop (deduplicated at 0.01 deg)
    sites_xy = dr[["lat", "lon"]].round(2).drop_duplicates().values.tolist()

    meta = dict(
        lat=lat.tolist(),
        lon=lon.tolist(),
        t=t.tolist(),
        n_pcs=len(GP_FEATS),
        shape=list(mean.shape),
        folds=folds,
        loglik_floor=LL_FLOOR,
        prior=dict(bw_km=PRIOR_BW_KM, bw_t=PRIOR_BW_T, floor=PRIOR_FLOOR, grid=GRID.tolist()),
        n_direct=len(dr),
        n_sites=n_sites,
        featured=[
            {"gid": g, "name": name, "place": place, "alt": {"name": a[0], "lat": a[1], "lon": a[2]}}
            for g, name, place, a in FEATURED if g in set(dr.gid)
        ],
        sites=sites_xy,
    )
    (out_dir / "meta.json").write_text(json.dumps(meta, separators=(",", ":")))

    # Compact per-sample table: [gid, group, locality, country, region, lat, lon, date, pc1..pc5, site_fold]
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
            int(r.site_fold),
        ])
    (out_dir / "samples.json").write_text(json.dumps(rows, separators=(",", ":")))

    stale = out_dir / "field.bin"  # full-data field from earlier builds: not held out, no longer used
    if stale.exists():
        stale.unlink()
    sz_bin = sum((out_dir / f"field_fold{k}.bin").stat().st_size for k in range(N_FOLDS)) / 1e6
    sz_smp = (out_dir / "samples.json").stat().st_size / 1e6
    print(f"built static explorer data in {out_dir}: field_fold*.bin={sz_bin:.2f} MB, samples.json={sz_smp:.2f} MB ({len(rows)} samples)")


if __name__ == "__main__":
    main()
