"""Figure 3: Site-grouped 5-fold cross-validation error for every model. Plot-only."""
from __future__ import annotations

import pandas as pd
import matplotlib.pyplot as plt

from gpbayes.paths import FIGS_DIR, RESULTS_DIR
from gpbayes.plotting import CAT, INK, INK2, apply_style

ROWS = [
    ("Baselines", "Mean date", "Average date", INK2),
    ("Baselines", "Location only (kNN, k=15)", "Location only", INK2),
    ("Random forests", "TPS-like: ancestry props (RF)", "TPS-like", CAT[1]),
    ("Random forests", "Ancestry PCs (RF)", "Ancestry PCs", CAT[1]),
    ("Random forests", "Ancestry + location (RF)", "Ancestry + location", CAT[2]),
    ("Random forests", "PC1-5 + location (RF)", "PCs + location", CAT[2]),
    ("GP-Bayes", "GP-Bayes, flat prior", "Flat prior", CAT[3]),
    ("GP-Bayes", "GP-Bayes, spatial prior", "Spatial prior", CAT[4]),
]


def main() -> None:
    apply_style()
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    t = pd.read_csv(RESULTS_DIR / "table_cv.csv").set_index("model")

    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    y, ys, heads, prev = 0.0, [], [], None
    for grp, *_ in ROWS:
        if grp != prev:
            if prev is not None:
                y += 0.45
            heads.append((y, grp))
            prev = grp
        ys.append(-y)
        y += 1.0

    xmax = 2150.0
    for yy, (_, m, _, c) in zip(ys, ROWS):
        v = t.loc[m, "MAE"]
        ax.barh(yy, v, color=c, height=0.7)
        ax.text(v, yy, f" {v:,.0f}", va="center", fontsize=6.8, color=INK)
        ax.text(xmax * 1.02, yy, f"{t.loc[m, 'within500']:.0f}%", va="center", ha="left", fontsize=6.8, color=INK)

    ax.text(xmax * 1.02, 1.0, "within\n500 y", va="bottom", ha="left", fontsize=6.3, color=INK2)
    ax.set_yticks(ys, [r[2] for r in ROWS], fontsize=7)
    for yy, g in heads:
        ax.text(-0.02, -yy + 0.58, g, transform=ax.get_yaxis_transform(), ha="right", fontsize=7, fontweight="bold")
    ax.set(xlim=(0, xmax), ylim=(-y + 0.4, 1.0))
    ax.set_xlabel("Mean absolute error (years)", fontsize=7.5)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=6.5)
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)

    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig14b_results_column.png", dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    main()
