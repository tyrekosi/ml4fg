"""Step 07: Coverage-vs-date confound audit and within-study processing-batch check (compute only).

Outputs:
  results/coverage_spearman.csv       overall, pre-floor, by-region, by-dtype, partial Spearman rho
  results/coverage_predictors_mae.csv site-grouped CV MAE of coverage/location/dtype predictors
  results/coverage_batch.csv          within-study rank-residualized rho by region
  results/coverage_batch_by_dtype.csv within-study rank-residualized rho for Shotgun vs Capture
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.neighbors import KNeighborsRegressor

from gpbayes.baselines import make_rf
from gpbayes.config import BAD_GROUP_RE, COUNTRY_TO_REGION, KNN_K, N_FOLDS
from gpbayes.data import load_dataset
from gpbayes.paths import ANNO_PATH, RESULTS_DIR


def dtype_cat(s: pd.Series) -> np.ndarray:
    s = s.fillna("")
    return np.select(
        [
            s.str.contains("diploid"),
            s.str.contains("Shotgun") & ~s.str.contains("1240k"),
            s.str.contains("1240k|Twist|390K"),
        ],
        ["Shotgun (diploid, high-cov)", "Shotgun", "Capture (1240k/Twist)"],
        "Other",
    )


def _rank_resid(v, groups):
    X = pd.get_dummies(groups.astype(str)).values.astype(float)
    r = rankdata(v)
    return r - X @ np.linalg.lstsq(X, r, rcond=None)[0]


def _rank_r2(v, groups):
    r = rankdata(v)
    res = _rank_resid(v, groups)
    return float(1.0 - res.var() / r.var())


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    d = load_dataset()
    dr = d[d.set == "direct"].copy()

    # Pre-coverage-floor cohort (same filters as 01_data.py except SNPs >= 20k)
    a = pd.read_csv(ANNO_PATH, sep="\t", dtype=str, low_memory=False)
    pre = pd.DataFrame({
        "gid": a.iloc[:, 0],
        "iid": a.iloc[:, 2],
        "first_pub": a.iloc[:, 5],
        "pub": a.iloc[:, 6],
        "method": a.iloc[:, 9],
        "date": pd.to_numeric(a.iloc[:, 10], errors="coerce"),
        "group": a.iloc[:, 14].fillna(""),
        "country": a.iloc[:, 16],
        "lat": pd.to_numeric(a.iloc[:, 17], errors="coerce"),
        "lon": pd.to_numeric(a.iloc[:, 18], errors="coerce"),
        "dtype": a.iloc[:, 21],
        "snps": pd.to_numeric(a.iloc[:, 29], errors="coerce"),
        "damage": pd.to_numeric(a.iloc[:, 40], errors="coerce"),
        "assess": a.iloc[:, 47].str.strip(),
    })
    pub_map = pre[["gid", "first_pub", "pub"]].drop_duplicates("gid")
    pre = pre[
        pre.method.str.startswith("Direct", na=False)
        & pre.date.between(100, 10_000)
        & pre.lat.between(25, 72)
        & pre.lon.between(-20, 60)
        & pre.assess.isin(["Pass", "PROVISIONAL_PASS", "MERGE_PASS"])
        & ~pre.group.str.contains(BAD_GROUP_RE)
    ]
    pre = pre.sort_values("snps", ascending=False).drop_duplicates("iid")
    pre["region"] = pre.country.str.strip().map(COUNTRY_TO_REGION).fillna("Other")
    dr = dr.merge(pre[["gid", "damage"]], on="gid", how="left").merge(pub_map, on="gid", how="left")
    dr["dcat"] = dtype_cat(dr.dtype)
    pre["dcat"] = dtype_cat(pre.dtype)

    # 1. Spearman correlations
    rows = []

    def add_sp(label, x, y, sub):
        r, p = spearmanr(x, y)
        rows.append(dict(analysis=label, subset=sub, n=len(x), rho=float(r), p=float(p)))

    add_sp("overall", dr.date, dr.snps, "analysis set (>=20k SNPs)")
    add_sp("overall", pre.date, pre.snps, "before coverage floor")
    for r_, g in dr.groupby("region"):
        add_sp("by region", g.date, g.snps, r_)
    for r_, g in dr.groupby("dcat"):
        add_sp("by data type", g.date, g.snps, r_)

    X = pd.get_dummies(dr[["region", "dcat"]], drop_first=False).values.astype(float)
    resid_x = lambda v: v - X @ np.linalg.lstsq(X, v, rcond=None)[0]
    rd, rs = resid_x(rankdata(dr.date)), resid_x(rankdata(dr.snps))
    rows.append(dict(
        analysis="partial (| region + data type)",
        subset="analysis set",
        n=len(dr),
        rho=float(np.corrcoef(rd, rs)[0, 1]),
        p=np.nan,
    ))
    ok = dr.damage.notna()
    add_sp("damage rate vs date (not a model feature)", dr.date[ok], dr.damage[ok], "analysis set, damage reported")
    t_sp = pd.DataFrame(rows)
    t_sp.to_csv(RESULTS_DIR / "coverage_spearman.csv", index=False)
    pre.loc[pre.snps < 20_000, ["date", "snps"]].to_csv(RESULTS_DIR / "coverage_excluded_points.csv", index=False)

    # 2. Coverage-only predictors on canonical site folds
    oof = pd.read_parquet(RESULTS_DIR / "oof_predictions.parquet")[["gid", "fold"]]
    dr_cv = dr.merge(oof, on="gid")
    preds = {k: np.zeros(len(dr_cv)) for k in ("mean", "cov", "loc", "loc+cov", "loc+cov+dtype", "loc (RF)")}
    D = pd.get_dummies(dr_cv.dcat).values
    for k in range(N_FOLDS):
        tr, te = (dr_cv.fold != k).values, (dr_cv.fold == k).values
        preds["mean"][te] = dr_cv.date[tr].mean()
        preds["cov"][te] = make_rf().fit(dr_cv.loc[tr, ["snps"]], dr_cv.date[tr]).predict(dr_cv.loc[te, ["snps"]])
        preds["loc"][te] = (
            KNeighborsRegressor(KNN_K, weights="distance")
            .fit(dr_cv.loc[tr, ["lat", "lon"]], dr_cv.date[tr])
            .predict(dr_cv.loc[te, ["lat", "lon"]])
        )
        L = dr_cv[["lat", "lon", "snps"]].values
        preds["loc+cov"][te] = make_rf().fit(L[tr], dr_cv.date[tr]).predict(L[te])
        LD = np.column_stack([L, D])
        preds["loc+cov+dtype"][te] = make_rf().fit(LD[tr], dr_cv.date[tr]).predict(LD[te])
        preds["loc (RF)"][te] = make_rf().fit(dr_cv.loc[tr, ["lat", "lon"]], dr_cv.date[tr]).predict(
            dr_cv.loc[te, ["lat", "lon"]]
        )
    mae = {k: float(np.abs(v - dr_cv.date).mean()) for k, v in preds.items()}
    pd.Series(mae).to_csv(RESULTS_DIR / "coverage_predictors_mae.csv")

    # 3. Processing-batch check by region (matches 08_coverage_batch.py)
    dr["pub_year"] = pd.to_numeric(dr.pub.str.extract(r"((?:19|20)\d\d)")[0])
    dr["first_year"] = pd.to_numeric(dr.first_pub.str.extract(r"((?:19|20)\d\d)")[0])
    brows = []
    for reg in ["Britain & Ireland", "E Europe & Steppe", "W & Central Europe", "Scandinavia & Baltic", "Italy & Balkans", "ALL"]:
        g = dr if reg == "ALL" else dr[dr.region == reg]
        g = g.dropna(subset=["pub_year"])
        gb = g[g.groupby("pub").pub.transform("size") >= 5]
        brows.append(dict(
            region=reg,
            n=len(g),
            n_studies=g.pub.nunique(),
            rho_date_snps=float(spearmanr(g.date, g.snps).statistic),
            rho_pubyear_snps=float(spearmanr(g.pub_year, g.snps).statistic),
            rho_firstyear_snps=float(spearmanr(g.first_year, g.snps, nan_policy="omit").statistic),
            rho_pubyear_date=float(spearmanr(g.pub_year, g.date).statistic),
            partial_given_pubyear=float(np.corrcoef(_rank_resid(g.date, g.pub_year), _rank_resid(g.snps, g.pub_year))[0, 1]),
            within_study_rho=float(np.corrcoef(_rank_resid(gb.date, gb.pub), _rank_resid(gb.snps, gb.pub))[0, 1]),
            n_within=len(gb),
            n_studies_within=gb.pub.nunique(),
            R2_snps_by_study=_rank_r2(gb.snps, gb.pub),
            R2_snps_by_date_bin=_rank_r2(gb.snps, gb.date // 500),
        ))
    pd.DataFrame(brows).to_csv(RESULTS_DIR / "coverage_batch.csv", index=False)

    # 4. Within-study check by sequencing type (Shotgun vs Capture on current 4,238 cohort)
    is_cap = dr.dtype.fillna("").str.contains("1240k|Twist|390K")
    is_shot = dr.dtype.fillna("").str.contains("Shotgun") & ~is_cap
    drows = []
    for label, mask in [("Capture", is_cap), ("Shotgun", is_shot), ("ALL", is_cap | is_shot)]:
        g = dr[mask].dropna(subset=["pub_year"])
        gb = g[g.groupby("pub").pub.transform("size") >= 2]
        drows.append(dict(
            subset=label,
            n=len(gb),
            studies=gb.pub.nunique(),
            rho_raw=float(spearmanr(gb.date, gb.snps).statistic),
            rho_within_study=float(np.corrcoef(_rank_resid(gb.date, gb.pub), _rank_resid(gb.snps, gb.pub))[0, 1]),
        ))
    pd.DataFrame(drows).to_csv(RESULTS_DIR / "coverage_batch_by_dtype.csv", index=False)
    print("coverage audit complete")


if __name__ == "__main__":
    main()
