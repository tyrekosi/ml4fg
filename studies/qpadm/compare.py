"""Step 3 of the qpAdm study: qpAdm weights next to the report's NNLS proportions, per target. Analysis only.

    python studies/qpadm/compare.py neolithic        (after qpadm.R)

For each target group, over the same radiocarbon-dated individuals qpAdm used:
  nnls_*     mean NNLS proportion (data/processed/features.parquet, the report's feature), and its standard error
  paper_*    qpAdm with the report's four sources: p, weights and standard errors
  best_*     the most parsimonious accepted model (fewest sources, then highest p), or empty if none passes

Writes results/studies/qpadm/<module>_vs_nnls.csv and prints a short summary.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from gpbayes.paths import DATA_DIR, FEATURES_PATH, RESULTS_DIR, SAMPLES_PATH

OUT = RESULTS_DIR / "studies" / "qpadm"


def main(name: str) -> None:
    spec = json.loads((DATA_DIR / "qpadm" / f"{name}.json").read_text())
    models = pd.read_csv(OUT / f"{name}_models.csv")
    pool = spec["pool"]

    s = pd.read_parquet(SAMPLES_PATH)
    s = s[(s.set == "direct") & s.group.isin(spec["targets"])]
    s = s.merge(pd.read_parquet(FEATURES_PATH)[["gid"] + [f"q_{p}" for p in pool]], on="gid", how="left")
    assert s[[f"q_{p}" for p in pool]].notna().all().all(), "NNLS proportions missing for some targets"
    q = s.groupby("group")[[f"q_{p}" for p in pool]]
    nn = q.mean().add_prefix("nnls_mean_").join(q.sem().add_prefix("nnls_se_"))
    nn.columns = [c.replace("q_", "") for c in nn.columns]

    rows = []
    for t in spec["targets"]:
        m = models[models.target == t]
        paper = m[m.paper_model].iloc[0]
        acc = m[m.accepted].sort_values(["n_sources", "p"], ascending=[True, False])
        row = dict(target=t, n=int(paper.n_target), paper_p=paper.p, paper_feasible=bool(paper.feasible),
                   n_accepted=len(acc), best_model=acc.model.iloc[0] if len(acc) else "", best_p=acc.p.iloc[0] if len(acc) else np.nan)
        for p in pool:
            row[f"nnls_{p}"] = nn.loc[t, f"nnls_mean_{p}"]
            row[f"nnls_se_{p}"] = nn.loc[t, f"nnls_se_{p}"]
            row[f"paper_{p}"] = paper[f"w_{p}"]
            row[f"paper_se_{p}"] = paper[f"se_{p}"]
            row[f"best_{p}"] = acc[f"w_{p}"].iloc[0] if len(acc) else np.nan
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f"{name}_vs_nnls.csv", index=False)

    pd.set_option("display.width", 200)
    show = out[["target", "n", "nnls_Steppe", "paper_Steppe", "paper_se_Steppe", "paper_p", "best_model", "best_p"]]
    print(show.round(3).to_string(index=False))
    if "Steppe" in pool:
        farmers = out[~out.target.str.contains("Mesolithic|Khvalynsk|Turkey")]
        print(f"\nfarmer targets ({len(farmers)}): mean steppe NNLS {farmers.nnls_Steppe.mean():.1%}, "
              f"qpAdm (report's sources) {farmers.paper_Steppe.mean():.1%}; "
              f"{(farmers.n_accepted > 0).sum()} have an accepted model, "
              f"{(farmers.best_model == 'WHG+AnatoliaN').sum()} of them need no steppe or Iran source")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "neolithic")
