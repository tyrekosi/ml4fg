"""Appendix Figure C2: Mean absolute error by true radiocarbon date bin. Plot-only."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from gpbayes.paths import FIGS_DIR, RESULTS_DIR
from gpbayes.plotting import CAT, INK2, apply_style

SHOW = [
    ("Location only (kNN, k=15)", "Location only"),
    ("TPS-like: ancestry props (RF)", "TPS-like (ancestry RF)"),
    ("Ancestry + location (RF)", "Ancestry + location RF"),
    ("GP-Bayes, flat prior", "GP-Bayes (flat prior)"),
    ("GP-Bayes, spatial prior", "GP-Bayes (spatial prior)"),
]


def main() -> None:
    apply_style()
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    oof = pd.read_parquet(RESULTS_DIR / "oof_predictions.parquet")
    bins = np.arange(0, 10_001, 1000)
    oof["bin"] = pd.cut(oof.date, bins, labels=bins[:-1] + 500)

    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    for j, (m, lbl) in enumerate(SHOW):
        e = (oof[m] - oof.date).abs().groupby(oof.bin, observed=True).mean()
        ax.plot(e.index.astype(float), e.values, color=CAT[j], linewidth=2, marker="o", markersize=4, label=lbl)
    n = oof.groupby("bin", observed=True).size()
    for x, c in n.items():
        ax.annotate(f"n={c}", (float(x), 0), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=6.5, color=INK2)
    ax.set(xlabel="True date (years BP)", ylabel="Mean absolute error (years)")
    ax.invert_xaxis()
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig6_error_by_date.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
