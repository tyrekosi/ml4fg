"""Step 3 of the qpAdm study: summarise a module per target, next to the report's NNLS proportions. Analysis only.

    python studies/qpadm/compare.py neolithic        (after qpadm.R)

For each target:
  nnls_*      the report's NNLS proportions (data/processed/features.parquet): the mean over a group's dated
              genomes, or the genome's own value; empty for the user's genome
  paper_*     qpAdm with the report's four sources, if the module includes that model: p, weights, SEs
  best_*      the most parsimonious accepted model (fewest sources, then highest p), or empty if none passes
  accepted    every accepted model, as "model (p)" separated by "; ", best first

Writes results/studies/qpadm/<module>_summary.csv and prints a short summary.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from gpbayes.config import ANCESTRY_SOURCES
from gpbayes.paths import DATA_DIR, FEATURES_PATH, RESULTS_DIR, SAMPLES_PATH

OUT = RESULTS_DIR / "studies" / "qpadm"
NNLS = list(ANCESTRY_SOURCES)


def nnls_by_target(spec: dict) -> pd.DataFrame:
    f = pd.read_parquet(FEATURES_PATH)[["gid"] + [f"q_{p}" for p in NNLS]]
    s = pd.read_parquet(SAMPLES_PATH)[["gid", "group", "set"]].merge(f, on="gid")
    grp = s[s.set == "direct"].groupby("group")[[f"q_{p}" for p in NNLS]].mean()
    one = s.drop_duplicates("gid").set_index("gid")[[f"q_{p}" for p in NNLS]]
    rows = {t: (grp.loc[t] if t in grp.index else one.loc[t] if t in one.index else pd.Series(np.nan, grp.columns))
            for t in spec["targets"]}
    return pd.DataFrame(rows).T.rename(columns=lambda c: c.replace("q_", "nnls_"))


def robustness(name: str, models: pd.DataFrame) -> None:
    """Per target and right-hand set: the report's model's steppe weight and p, and whether WHG+AnatoliaN passes."""
    paper = models[models.paper_model].set_index(["target", "right_set"])
    two = models[models.model == "WHG+AnatoliaN"].set_index(["target", "right_set"])
    r = pd.DataFrame(dict(paper_p=paper.p, paper_Steppe=paper.w_Steppe, paper_se_Steppe=paper.se_Steppe,
                          whg_anatolia_p=two.p, whg_anatolia_accepted=two.accepted)).reset_index()
    r.to_csv(OUT / f"{name}_robustness.csv", index=False)
    g = r.groupby("target").agg(steppe_min=("paper_Steppe", "min"), steppe_max=("paper_Steppe", "max"),
                                two_way_pass=("whg_anatolia_accepted", "mean"))
    print(g.round(3).to_string(), "\n")


def main(name: str) -> None:
    spec = json.loads((DATA_DIR / "qpadm" / f"{name}.json").read_text())
    models = pd.read_csv(OUT / f"{name}_models.csv")
    if "right_set" in models and models.right_set.nunique() > 1:
        robustness(name, models)
    models = models[models.right_set == "all"] if "right_set" in models else models
    pool = spec["pool"]
    nn = nnls_by_target(spec)

    rows = []
    for t in spec["targets"]:
        m = models[models.target == t]
        acc = m[m.accepted].sort_values(["n_sources", "p"], ascending=[True, False])
        row = dict(target=t, label=spec["labels"][t], n=spec["n"][t], blocks=int(m.blocks.iloc[0]) if len(m) else 0,
                   n_models=len(m), n_accepted=len(acc),
                   best_model=acc.model.iloc[0] if len(acc) else "", best_p=acc.p.iloc[0] if len(acc) else np.nan,
                   accepted="; ".join(f"{a} ({p:.2f})" for a, p in zip(acc.model, acc.p)))
        for p in pool:
            row[f"best_{p}"] = acc[f"w_{p}"].iloc[0] if len(acc) else np.nan
        paper = m[m.paper_model]
        if len(paper):
            row["paper_p"], row["paper_feasible"] = paper.p.iloc[0], bool(paper.feasible.iloc[0])
            for p in NNLS:
                row[f"paper_{p}"], row[f"paper_se_{p}"] = paper[f"w_{p}"].iloc[0], paper[f"se_{p}"].iloc[0]
        row |= nn.loc[t].to_dict()
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f"{name}_summary.csv", index=False)

    pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 70)
    cols = ["label", "n", "n_accepted", "best_model", "best_p"] + (["nnls_Steppe", "paper_Steppe", "paper_p"] if "paper_p" in out else [])
    print(out[cols].round(3).to_string(index=False))
    if name == "neolithic":
        farmers = out[~out.target.str.contains("Mesolithic|Khvalynsk|Turkey")]
        print(f"\nfarmer targets ({len(farmers)}): mean steppe NNLS {farmers.nnls_Steppe.mean():.1%}, "
              f"qpAdm (report's sources) {farmers.paper_Steppe.mean():.1%}; "
              f"{(farmers.n_accepted > 0).sum()} have an accepted model, "
              f"{(farmers.best_model == 'WHG+AnatoliaN').sum()} of them need no steppe or Iran source")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "neolithic")
