"""Step 10: Build compute caches for the worked case studies (Motya I22232 and Trypillia VERT031).

Figure scripts (figures/fig01_overview.py and figures/fig10_case_studies.py) read these caches
and never refit a GP.

Outputs:
  results/case_studies/walk_cache.pkl
  results/case_studies/walk_motya.pkl
  results/case_studies/motya_ctx.parquet
  results/case_studies/tryp.pkl
"""
from __future__ import annotations

import pickle
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from gpbayes import GPBayes, GP_FEATS, GRID, QS, SCALE, learn_kernel
from gpbayes.data import load_dataset
from gpbayes.paths import CASE_STUDIES_DIR, RESULTS_DIR


def _post(ll):
    z = ll - ll.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def build_motya(d: pd.DataFrame) -> None:
    K = int(d.loc[d.gid == "I22232.AG", "fold"].iloc[0])
    tr, te = d[d.fold != K], d[d.fold == K].reset_index(drop=True)
    gp = GPBayes(learn_kernel(tr)).fit(tr)
    ll = gp.loglik(te)
    lp = np.stack([gp.prior(a, b) for a, b in zip(te.lat, te.lon)])
    Pf, Ps = _post(ll), _post(ll + lp)
    med = lambda P: GRID[np.argmax(np.cumsum(P, 1) >= 0.5, 1)]
    te["flat"], te["spat"] = med(Pf), med(Ps)
    te["ef"], te["es"] = (te.flat - te.date).abs(), (te.spat - te.date).abs()
    te["nmodes"] = [len(find_peaks(p, prominence=p.max() * 0.15)[0]) for p in Pf]

    with open(CASE_STUDIES_DIR / "walk_cache.pkl", "wb") as fh:
        pickle.dump(dict(te=te, tr=tr[["lat", "lon", "date"]], Pf=Pf, Ps=Ps, ll=ll, lp=lp, kernel=gp.kernel), fh)

    r = te[te.gid == "I22232.AG"].iloc[0]
    Q = np.column_stack([np.full(len(GRID), r.lat), np.full(len(GRID), r.lon), GRID]) / SCALE
    mu, sd = gp.gp.predict(Q, return_std=True)
    y = r[GP_FEATS].values.astype(float)
    with open(CASE_STUDIES_DIR / "walk_motya.pkl", "wb") as fh:
        pickle.dump(dict(mu=mu, sd=sd, y=y, lat=r.lat, lon=r.lon, date=r.date, snps=r.snps, locality=r.locality), fh)

    # Geographic & PC-space neighbours of Motya
    km = 6371.0 * 2.0 * np.arcsin(np.sqrt(
        np.sin(np.radians(d.lat - r.lat) / 2) ** 2
        + np.cos(np.radians(r.lat)) * np.cos(np.radians(d.lat)) * np.sin(np.radians(d.lon - r.lon) / 2) ** 2
    ))
    X = d[GP_FEATS].values
    sdv = X.std(0)
    gdist = np.sqrt((((X - r[GP_FEATS].values.astype(float)) / sdv) ** 2).sum(1))
    ctx = d.copy()
    ctx["km"] = km
    ctx["gdist"] = gdist
    ctx[["gid", "group", "locality", "country", "lat", "lon", "date", "km", "gdist", "fold"] + QS + GP_FEATS].to_parquet(
        CASE_STUDIES_DIR / "motya_ctx.parquet"
    )
    print("built Motya caches")


def build_trypillia(d: pd.DataFrame) -> None:
    r = d[d.gid == "VERT031.SG"].iloc[0]
    tr = d[d.fold != r.fold]
    gp = GPBayes(learn_kernel(tr)).fit(tr)
    places = {"Verteba Cave": (r.lat, r.lon), "Sicily": (37.5, 14.0), "Tuscany": (43.3, 11.3)}
    curves = {}
    for name, (la, lo) in places.items():
        Q = np.column_stack([np.full(len(GRID), la), np.full(len(GRID), lo), GRID]) / SCALE
        curves[name] = gp.gp.predict(Q, return_std=True)
    y = r[GP_FEATS].values.astype(float)
    ll = gp.loglik(d[d.gid == r.gid])
    lp = gp.prior(r.lat, r.lon)
    res = {}
    for name, (la, lo) in places.items():
        q = d[d.gid == r.gid].copy()
        q["lat"], q["lon"] = la, lo
        l = gp.loglik(q)[0]
        p = np.exp(l - l.max())
        res[name] = p / p.sum()
    with open(CASE_STUDIES_DIR / "tryp.pkl", "wb") as fh:
        pickle.dump(
            dict(
                row=r, curves=curves, y=y, ll=ll[0], lp=lp, post_by_place=res, places=places,
                sites=tr[["lat", "lon", "date", "group"] + GP_FEATS + QS],
            ),
            fh,
        )
    print("built Trypillia cache")


def main() -> None:
    CASE_STUDIES_DIR.mkdir(parents=True, exist_ok=True)
    d = load_dataset()
    d = d[d.set == "direct"].reset_index(drop=True)
    oof = pd.read_parquet(RESULTS_DIR / "oof_predictions.parquet")[["gid", "fold"]]
    d = d.merge(oof, on="gid")
    build_motya(d)
    build_trypillia(d)


if __name__ == "__main__":
    main()
