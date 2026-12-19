"""Step 06: Publication-grouped 5-fold CV, saved GP arrays (site/study/block), and full-data web grid.

Outputs:
  results/validation/arrays_{site,study,block}.npz
  results/validation/variants_{site,study,block}.csv
  results/validation/rf_study.csv
  results/web/field_grid.npz
  results/web/samples.parquet
"""
from __future__ import annotations

import sys
import time
import numpy as np
import pandas as pd

from gpbayes import GPBayes, GP_FEATS, PCS, QS, SCALE, learn_kernel, metrics
from gpbayes.baselines import baselines
from gpbayes.data import load_dataset
from gpbayes.evaluate import add_true_residuals, block_fit_source, load_arrays, no_fit, run_variants
from gpbayes.likelihoods import gaussian
from gpbayes.paths import VALIDATION_DIR, WEB_RESULTS_DIR
from gpbayes.posterior import fit_temperature
from gpbayes.splits import attach_folds, block_split, publications, site_splits, study_splits

K = len(GP_FEATS)


def coverage_noise_slope(gpb, tr):
    r2 = (tr[GP_FEATS].values - gpb.gp.predict(tr[["lat", "lon", "date"]].values / SCALE)) ** 2
    A = np.column_stack([np.ones(len(tr)), 1.0 / tr.snps.values])
    return np.array([max(0.0, np.linalg.lstsq(A, r2[:, k], rcond=None)[0][1]) for k in range(K)])


def predict_split(split, folds):
    parts = []
    for k, (tr, te) in enumerate(folds):
        t0 = time.time()
        gpb = GPBayes(learn_kernel(tr)).fit(tr)
        mu, sd = gpb.predict(te)
        lp = np.stack([gpb.prior(a, b) for a, b in zip(te.lat, te.lon)]).astype(np.float32)
        b = coverage_noise_slope(gpb, tr)
        parts.append(dict(
            mu=mu.astype(np.float32),
            sd=sd.astype(np.float32),
            lp=lp,
            y=te[GP_FEATS].values.astype(np.float32),
            date=te.date.values,
            snps=te.snps.values,
            gid=te.gid.values,
            fold=np.full(len(te), k),
            b=np.repeat(b[None], len(te), 0),
            inv=np.full(len(te), float(np.mean(1.0 / tr.snps.values))),
        ))
        print(f"  {split}: fold {k} done (n_test={len(te)}, {time.time() - t0:.0f}s)", flush=True)
    A = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    np.savez_compressed(VALIDATION_DIR / f"arrays_{split}.npz", **A)
    return add_true_residuals(A)


def ll_base(A, _):
    return gaussian(A["y"], A["mu"], A["sd"])


def ll_pc14(A, _):
    return gaussian(A["y"], A["mu"], A["sd"], pcs=range(4))


def ll_hetero(A, _):
    return gaussian(A["y"], A["mu"], A["sd"], extra_var=A["b"] * (1.0 / A["snps"] - A["inv"])[:, None])


def temp_fit(ll, prior):
    return lambda Ao: {"T": fit_temperature(ll(Ao, {}), Ao["lp"] if prior == "spatial" else None, Ao["date"])}


def evaluate(A, split, fit_on=None):
    tables, pers = [], []
    for prior in ("flat", "spatial"):
        V = {"base": (no_fit, ll_base), "pc1-4": (no_fit, ll_pc14), "hetero": (no_fit, ll_hetero)}
        for name, ll in (("base", ll_base), ("pc1-4", ll_pc14), ("hetero", ll_hetero)):
            V[f"{name}+temp"] = (temp_fit(ll, prior), ll)
        t, per, _ = run_variants(A, V, split, priors=(prior,), fit_on=fit_on)
        tables.append(t)
        pers.append(per)
    t = pd.concat(tables)
    order = ["base", "pc1-4", "hetero", "base+temp", "pc1-4+temp", "hetero+temp"]
    t = t.assign(o=t.variant.map(order.index)).sort_values(["prior", "o"]).drop(columns="o")
    t.to_csv(VALIDATION_DIR / f"variants_{split}.csv", index=False)
    pd.concat([pers[0], pers[1].drop(columns=["gid", "date"])], axis=1).to_parquet(
        VALIDATION_DIR / f"per_sample_{split}.parquet"
    )
    print(f"\n=== {split} variants ===\n", t.round(1).to_string(index=False))


def main() -> None:
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    WEB_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    d = load_dataset()
    d = attach_folds(d[d.set == "direct"].reset_index(drop=True))

    if "--eval-only" in sys.argv:
        site_A = load_arrays("site")
        evaluate(site_A, "site")
        evaluate(load_arrays("study"), "study")
        evaluate(load_arrays("block"), "block", fit_on=block_fit_source(site_A))
        return

    site_A = predict_split("site", site_splits(d))
    evaluate(site_A, "site")

    folds = study_splits(d)
    rf = {}
    for _, (tr, te) in enumerate(folds):
        for name, p in baselines(tr, te).items():
            rf.setdefault(name, np.zeros(len(d)))[te.index] = p
    rft = pd.DataFrame([dict(model=n, **metrics(d.date.values, p)) for n, p in rf.items()])
    rft.to_csv(VALIDATION_DIR / "rf_study.csv", index=False)
    print("\n=== Study-grouped baselines ===\n", rft.round(1).to_string(index=False))

    study_A = predict_split("study", folds)
    evaluate(study_A, "study")

    block_A = predict_split("block", [block_split(d)])
    evaluate(block_A, "block", fit_on=block_fit_source(site_A))

    # Full-data field export for the interactive web explorer
    kern = learn_kernel(d)
    gpb = GPBayes(kern).fit(d)
    lat = np.arange(30.0, 71.0, 1.0)
    lon = np.arange(-15.0, 61.0, 1.0)
    tt = np.arange(0.0, 10_001.0, 250.0)
    LA, LO, TT = np.meshgrid(lat, lon, tt, indexing="ij")
    mu, sd = gpb.predict_points(LA.ravel(), LO.ravel(), TT.ravel(), chunk=10_000)
    shape = LA.shape + (K,)
    np.savez_compressed(
        WEB_RESULTS_DIR / "field_grid.npz",
        lat=lat,
        lon=lon,
        t=tt,
        mean=mu.reshape(shape).astype(np.float16),
        sd=sd.reshape(shape).astype(np.float16),
        kernel=str(kern),
    )
    allv = load_dataset()
    allv = allv[allv.set.isin(["direct", "context", "modern"])][
        ["gid", "iid", "group", "locality", "country", "region", "lat", "lon", "date", "date_sd", "set", "snps", "dtype"]
        + PCS
        + QS
    ].copy()
    allv["pub"] = publications(allv.gid.values)
    allv.to_parquet(WEB_RESULTS_DIR / "samples.parquet")
    print(f"wrote web exports: grid={shape}, samples={len(allv)}")


if __name__ == "__main__":
    main()
