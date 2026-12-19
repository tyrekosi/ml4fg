"""Step 09: Site-grouped CV MAE broken down by region and archaeological period (compute only).

Outputs:
  results/performance_by_group.csv
"""
from __future__ import annotations

import pandas as pd

from gpbayes.config import REGION_ORDER
from gpbayes.paths import RESULTS_DIR

MODELS = [
    ("TPS-like: ancestry props (RF)", "TPS-like (ancestry only)"),
    ("Ancestry + location (RF)", "Ancestry + location"),
    ("GP-Bayes, flat prior", "GP-Bayes (flat prior)"),
    ("GP-Bayes, spatial prior", "GP-Bayes (spatial prior)"),
]
PERIODS = [
    (8000, 10000, "Mesolithic\n(>8,000 BP)"),
    (5000, 8000, "Neolithic\n(8,000–5,000)"),
    (4000, 5000, "Steppe transition\n(5,000–4,000)"),
    (2000, 4000, "Bronze & Iron Age\n(4,000–2,000)"),
    (0, 2000, "Historical\n(<2,000 BP)"),
]


def main() -> None:
    o = pd.read_parquet(RESULTS_DIR / "oof_predictions.parquet")
    o["period"] = None
    for lo, hi, name in PERIODS:
        o.loc[(o.date > lo) & (o.date <= hi), "period"] = name

    def table(col, order):
        rows = []
        for g in order:
            s = o if g == "All" else o[o[col] == g]
            r = {"group": g, "n": len(s)}
            for m, lab in MODELS:
                r[lab] = (s[m] - s.date).abs().mean()
            rows.append(r)
        return pd.DataFrame(rows)

    regs = [r for r in REGION_ORDER if r != "Other"]
    regs = sorted(regs, key=lambda r: -(o[o.region == r]["Ancestry + location (RF)"] - o[o.region == r].date).abs().mean())
    treg = table("region", regs + ["All"])
    tper = table("period", [p[2] for p in PERIODS])
    out = pd.concat([treg.assign(kind="region"), tper.assign(kind="period")]).round(0)
    out.to_csv(RESULTS_DIR / "performance_by_group.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
