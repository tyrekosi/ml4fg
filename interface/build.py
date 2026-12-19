"""Build the static GitHub Pages explorer data from the pipeline's exported field grid.

Reads:
  results/web/field_fold{k}.npz  held-out field per site fold (41 lat x 76 lon x 41 t x 5 PCs; interface/export_fields.py)
  results/web/samples.parquet    direct-dated individuals with PC1-5, findspot, true date (pipeline/06_harder_splits.py)

Writes:
  docs/data/meta.json            grid axes, per-fold quantization, prior settings, featured genomes, findspots
  docs/data/field_fold{k}.bin    packed little-endian Int16 [mean, sd] for fold k
  docs/data/loglik.bin           Int16 exact held-out log-likelihood at each true findspot (4,238 x 201 dates)
  docs/data/pca.json             present-day PC1/PC2, axis limits, per-period densest-half outlines (ancestry panels)
  docs/data/samples.json         compact array of all 4,238 directly dated individuals, with site fold,
                                 then any genomes from interface/extra_genomes.json (date null, fold 5)
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

from gpbayes.config import GP_FEATS, GRID, PRIOR_BW_KM, PRIOR_BW_T, PRIOR_FLOOR
from gpbayes.paths import DOCS_DIR, ROOT, WEB_RESULTS_DIR
from gpbayes.splits import N_FOLDS, attach_folds

# Ancestry-space panels: same periods, axis limits and densest-half outlines as figures/fig02_pca_periods.py
PCA_PERIODS = [
    ("Mesolithic", 8000, 10_001),
    ("Neolithic", 5000, 8000),
    ("Steppe transition", 4000, 5000),
    ("Bronze & Iron Age", 2000, 4000),
    ("Historical", 0, 2000),
]


def _pca_panels(dr: pd.DataFrame, modern: pd.DataFrame) -> dict:
    """PC1/PC2 for present-day genomes, shared axis limits, and the outline of the densest half of each period."""
    import contourpy
    from scipy.stats import gaussian_kde

    xl = (dr.PC1.quantile(0.002) - 5, dr.PC1.quantile(0.998) + 5)
    yl = (dr.PC2.quantile(0.002) - 5, dr.PC2.quantile(0.998) + 5)
    yb = (yl[0], dr.PC2.max() + 6)
    gx, gy = np.mgrid[xl[0]:xl[1]:200j, yl[0]:yl[1]:200j]
    G = np.vstack([gx.ravel(), gy.ravel()])
    periods = []
    for name, lo, hi in PCA_PERIODS:
        pts = dr.loc[(dr.date >= lo) & (dr.date < hi), ["PC1", "PC2"]].values
        kde = gaussian_kde(pts.T, bw_method=0.35)
        level = np.quantile(kde(pts.T), 0.5)
        lines = contourpy.contour_generator(gx, gy, kde(G).reshape(gx.shape)).lines(level)
        periods.append(dict(name=name, lo=lo, hi=hi, n=len(pts),
                            outline=[np.round(l, 1).tolist() for l in lines if len(l) > 2]))
    return dict(
        xlim=[round(float(v), 1) for v in xl], ylim=[round(float(v), 1) for v in yb],
        periods=periods,
        modern=np.round(modern[["PC1", "PC2"]].values, 1).tolist(),
    )


LL_FLOOR = 80.0  # log-likelihood units below each genome's best date; exp(-80) is zero for display and summaries

# Genomes offered as starting points: (id, short name, findspot label, second place for step 5).
# Chosen to cover every period and the regions the model treats differently, misses as well as hits.
FEATURED = [
    ("I22232.AG", "Punic Motya", "Motya, Sicily", ("Prague", 50.08, 14.42)),
    ("VERT031.SG", "Trypillia", "Verteba Cave, Ukraine", ("Sicily", 37.54, 12.26)),
    ("Loschbour.DG", "Loschbour hunter-gatherer", "Luxembourg", ("Anatolia", 38.5, 33.0)),
    ("Asp6.SG", "LBK farmer", "Asparn, Austria", ("Britain", 52.17, 0.11)),
    ("I6729.SG", "Yamnaya herder", "Samara, Russia", ("Prague", 50.08, 14.42)),
    ("I3255.SG", "Bell Beaker", "England", ("Iberia", 40.0, -4.0)),
    ("Iceman.SG", "Ötzi the Iceman", "Ötztal Alps, Italy", ("Britain", 52.17, 0.11)),
    ("KK1.SG", "Caucasus hunter-gatherer", "Kotias Klde, Georgia", ("Prague", 50.08, 14.42)),
    ("WC1.SG", "Zagros early farmer", "Wezmeh Cave, Iran", ("Iberia", 40.0, -4.0)),
    ("KFH2.AG", "Levant Neolithic", "Kefar HaHoresh, Israel", ("Scandinavia", 59.5, 15.0)),
    ("ETM012.AG", "Early Bronze Age Ebla", "Tell Mardikh, Syria", ("Britain", 52.17, 0.11)),
    ("I11794.AG", "Phoenician", "Akhziv, Israel", ("Sicily", 37.54, 12.26)),
    ("SI-53.SG", "Medieval Sidon", "Sidon, Lebanon", ("Scandinavia", 59.5, 15.0)),
    ("oub002.SG", "North African forager", "Ifri Ouberrid, Morocco", ("Iberia", 40.0, -4.0)),
    ("VK483.SG", "Viking", "Salme, Estonia", ("Sicily", 37.54, 12.26)),
    ("Hum2.SG", "Norwegian hunter-gatherer", "Hummervikholmen, Norway", ("Anatolia", 38.5, 33.0)),
    ("I1633.SG", "Kura-Araxes", "Kalavan, Armenia", ("the steppe", 50.0, 45.0)),
    ("SZ43.SG", "Lombard-era", "Szólád, Hungary", ("Iberia", 40.0, -4.0)),
]
EXTRA_PATH = ROOT / "interface" / "extra_genomes.json"   # genomes never in training (e.g. a consumer genome)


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
    for k in range(N_FOLDS + 1):   # fold N_FOLDS: fit on all dated genomes, for extra genomes only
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

    # mobest's field (interface/mobest/fields.R), same grid and folds, packed the same way; optional
    mobest_folds = []
    if all((WEB_RESULTS_DIR / "mobest" / f"fold{k}.bin").exists() for k in range(N_FOLDS + 1)):
        for k in range(N_FOLDS + 1):
            b = np.fromfile(WEB_RESULTS_DIR / "mobest" / f"fold{k}.bin", dtype="<f4")
            n = b.size // 2
            q_mean, mean_lo, mean_scale = _quantize_i16(b[:n].reshape(mean.shape))
            q_sd, sd_lo, sd_scale = _quantize_i16(b[n:].reshape(mean.shape))
            with open(out_dir / f"mobest_fold{k}.bin", "wb") as fh:
                fh.write(q_mean.tobytes())
                fh.write(q_sd.tobytes())
            mobest_folds.append(dict(mean_q=[mean_lo, mean_scale], sd_q=[sd_lo, sd_scale],
                                     kernel="mobest 1.0.0 default: 800 km, 800 y, nugget 0.1"))

    # Exact held-out log-likelihood at each true findspot on the 50-year grid, in samples.json order:
    # shifted so each row's maximum is 0, clipped at -LL_FLOOR, packed as Int16.
    extras = json.loads(EXTRA_PATH.read_text()) if EXTRA_PATH.exists() else []
    ll = np.stack([loglik[g] for g in list(dr.gid) + [e["gid"] for e in extras]]).astype(np.float64)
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
        mobest_folds=mobest_folds,
        loglik_floor=LL_FLOOR,
        prior=dict(bw_km=PRIOR_BW_KM, bw_t=PRIOR_BW_T, floor=PRIOR_FLOOR, grid=GRID.tolist()),
        n_direct=len(dr),
        n_sites=n_sites,
        featured=[
            {"gid": g, "name": name, "place": place, "alt": {"name": a[0], "lat": a[1], "lon": a[2]}}
            for g, name, place, a in FEATURED if g in set(dr.gid)
        ] + [
            {"gid": e["gid"], "name": e["name"], "place": e["place"], "short": e.get("short", ""), "note": e.get("note", ""),
             "no_date_note": e.get("no_date_note", ""), "alt": e["alt"]}
            for e in extras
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
    for e in extras:   # no radiocarbon date; fold N_FOLDS = the field fit on all dated genomes
        rows.append([e["gid"], e["name"], e["place"], "", "", e["lat"], e["lon"], None,
                     *[round(float(v), 3) for v in e["pcs"]], N_FOLDS])
    (out_dir / "samples.json").write_text(json.dumps(rows, separators=(",", ":")))

    # Present-day populations (the PCA basis panel) as 5-PC centroids, for the nearest-neighbour list
    mod = samples[(samples["set"] == "modern") & ~samples["group"].fillna("").str.contains("QCremove|Ignore|outlier|contam", case=False)]
    cen = mod.groupby("group")[list(GP_FEATS)].agg(["mean"]).droplevel(1, axis=1).join(mod.groupby("group").size().rename("n"))
    moderns = [[g, int(r.n), *[round(float(r[f]), 3) for f in GP_FEATS]] for g, r in cen.iterrows() if r.n >= 3]
    (out_dir / "moderns.json").write_text(json.dumps(moderns, separators=(",", ":"), ensure_ascii=False))

    from admixture import build as build_admixture   # NNLS splits + accepted qpAdm models
    n_fit = build_admixture(dr, out_dir, {e["gid"] for e in extras})
    print(f"admixture.json: qpAdm fits for {n_fit} genomes/groups", flush=True)

    stale = out_dir / "field.bin"  # full-data field from earlier builds: not held out, no longer used
    if stale.exists():
        stale.unlink()
    pca = _pca_panels(dr, samples[samples["set"] == "modern"])
    (out_dir / "pca.json").write_text(json.dumps(pca, separators=(",", ":")))

    sz_bin = sum((out_dir / f"field_fold{k}.bin").stat().st_size for k in range(N_FOLDS + 1)) / 1e6
    sz_smp = (out_dir / "samples.json").stat().st_size / 1e6
    print(f"built static explorer data in {out_dir}: field_fold*.bin={sz_bin:.2f} MB, samples.json={sz_smp:.2f} MB ({len(rows)} samples)")


if __name__ == "__main__":
    main()
