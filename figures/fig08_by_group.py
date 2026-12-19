"""Appendix Figure C1: Mean absolute error by region and archaeological period. Plot-only."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from gpbayes.paths import FIGS_DIR, RESULTS_DIR
from gpbayes.plotting import CAT, SURF, apply_style

MODELS = [
    ("TPS-like (ancestry only)", CAT[1]),
    ("Ancestry + location", CAT[2]),
    ("GP-Bayes (flat prior)", CAT[3]),
    ("GP-Bayes (spatial prior)", CAT[4]),
]
DODGE = [0.24, 0.08, -0.08, -0.24]


def main() -> None:
    apply_style()
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    perf = pd.read_csv(RESULTS_DIR / "performance_by_group.csv")
    treg = perf[perf.kind == "region"].reset_index(drop=True)
    tper = perf[perf.kind == "period"].reset_index(drop=True)

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, t, title in [(axs[0], treg, "By region"), (axs[1], tper, "By period")]:
        y = np.arange(len(t))[::-1].astype(float)
        for k in range(0, len(t), 2):
            ax.axhspan(y[k] - 0.5, y[k] + 0.5, color="#f1f0ec", zorder=0, linewidth=0)
        for (lab, c), dy in zip(MODELS, DODGE):
            ax.plot(t[lab], y + dy, "o", color=c, markersize=5, markeredgecolor=SURF, markeredgewidth=0.8, label=lab)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{g.replace(chr(10), ' ')} (n={int(n):,})" for g, n in zip(t.group, t.n)])
        ax.set(xlabel="Mean absolute error (years)", title=title, xlim=(0, 1550), ylim=(-0.5, len(t) - 0.5))
        ax.grid(axis="y", visible=False)
    axs[0].get_yticklabels()[-1].set_fontweight("bold")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.93), fontsize=8)
    fig.suptitle("Error by region and archaeological period", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIGS_DIR / "fig11_performance_by_group.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
