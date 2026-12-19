"""Regional ancestry turnover vs sample count as predictors of regional GP-Bayes error.

Outputs:
  results/studies/sampling_structure.csv
"""
from __future__ import annotations

from itertools import permutations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from gpbayes.config import GP_FEATS
from gpbayes.data import load_dataset
from gpbayes.paths import RESULTS_DIR, STUDIES_RESULTS_DIR

PERIODS = [
    ("Mesolithic", 8000, 10_001),
    ("Neolithic", 5000, 8000),
    ("Steppe transition", 4000, 5000),
    ("Bronze & Iron Age", 2000, 4000),
    ("Historical", 0, 2000),
]
REG_ORDER = [
    "Britain & Ireland", "W & Central Europe", "Scandinavia & Baltic", "Iberia",
    "Italy & Balkans", "E Europe & Steppe", "Near East & Caucasus",
]


def turnover(d: pd.DataFrame, feats=GP_FEATS) -> pd.Series:
    out = {}
    for r, g in d.groupby("region"):
        t = g.date.values.astype(float)
        vals = []
        for k in feats:
            y = g[k].to_numpy(float)
            if y.std() < 1e-9 or len(y) < 10:
                continue
            pred = np.polyval(np.polyfit(t, y, 1), t)
            vals.append(1.0 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())
        out[r] = float(np.mean(vals)) if vals else np.nan
    return pd.Series(out)


def perm_spearman(x, y):
    obs = float(spearmanr(x, y).statistic)
    null = [float(spearmanr(list(p), y).statistic) for p in permutations(x)]
    return obs, float(np.mean(np.abs(null) >= abs(obs)))


def main() -> None:
    STUDIES_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    d = load_dataset()
    d = d[(d.set == "direct") & (d.region != "Other")].copy()
    perf = pd.read_csv(RESULTS_DIR / "performance_by_group.csv")
    perf = perf[perf.kind == "region"].set_index("group")["GP-Bayes (spatial prior)"]

    d["period"] = pd.NA
    for name, lo, hi in PERIODS:
        d.loc[(d.date >= lo) & (d.date < hi), "period"] = name
    M = (
        d.pivot_table(index="region", columns="period", values="gid", aggfunc="count")
        .reindex(index=REG_ORDER, columns=[p[0] for p in PERIODS])
        .fillna(0)
        .astype(int)
    )
    tv = turnover(d).reindex(REG_ORDER)
    mae = perf.reindex(REG_ORDER)
    tab = M.copy()
    tab["total"] = M.sum(axis=1)
    tab["turnover_r2"] = tv.round(3)
    tab["mae_gpbayes_spatial"] = mae
    tab.to_csv(STUDIES_RESULTS_DIR / "sampling_structure.csv")

    rho_t, p_t = perm_spearman(tab["turnover_r2"].values, tab["mae_gpbayes_spatial"].values)
    rho_n, p_n = perm_spearman(tab["total"].values, tab["mae_gpbayes_spatial"].values)
    print(tab.to_string())
    print(f"\nSpearman(turnover_r2, MAE) = {rho_t:+.3f} (exact perm p = {p_t:.3f})")
    print(f"Spearman(total, MAE)       = {rho_n:+.3f} (exact perm p = {p_n:.3f})")


if __name__ == "__main__":
    main()
