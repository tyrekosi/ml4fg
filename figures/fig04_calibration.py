"""Figure 4: Calibration of GP-Bayes on held-out sites (coverage curve and PIT histograms). Plot-only."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from gpbayes.paths import FIGS_DIR, RESULTS_DIR
from gpbayes.plotting import CAT, GRID_COLOR, INK, INK2, SURF, apply_style


def main() -> None:
    apply_style()
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    oof = pd.read_parquet(RESULTS_DIR / "oof_predictions.parquet")
    priors = [("flat", "Flat prior", CAT[3]), ("spatial", "Spatial prior", CAT[4])]
    levels = np.arange(0.05, 0.951, 0.05)

    fig, (a, b) = plt.subplots(2, 1, figsize=(3.6, 5.0), gridspec_kw=dict(height_ratios=[1.15, 1]))
    a.fill_between([0, 100], [0, 100], 0, color=GRID_COLOR, alpha=0.55, linewidth=0, zorder=0)
    a.plot([0, 100], [0, 100], color=INK2, linestyle="--", linewidth=1)
    a.text(70, 30, "too confident", fontsize=7.5, color=INK2, ha="center")
    a.text(30, 72, "too cautious", fontsize=7.5, color=INK2, ha="center")

    for pr, lbl, c in priors:
        pit = oof[f"GP-Bayes, {pr} prior|pit"].values
        cov = np.array([((pit >= (1 - L) / 2) & (pit <= 1 - (1 - L) / 2)).mean() for L in levels])
        a.plot(100 * levels, 100 * cov, color=c, linewidth=2, label=lbl)
        a.plot(90, 100 * cov[levels.round(2).tolist().index(0.9)], "o", color=c, markersize=5,
               markeredgecolor=SURF, markeredgewidth=1)
        c90 = ((oof.date >= oof[f"GP-Bayes, {pr} prior|lo"]) & (oof.date <= oof[f"GP-Bayes, {pr} prior|hi"])).mean()
        a.annotate(
            f"{100 * c90:.0f}%", (90, 100 * cov[-2]),
            xytext=(-12, 6 if pr == "flat" else -12), textcoords="offset points",
            fontsize=7, color=INK, ha="right", va="center",
        )
    a.set(xlim=(0, 100), ylim=(0, 100), xlabel="Credible interval the model claims (%)",
          ylabel="True dates inside it (%)")
    a.set_title("a  Do the intervals mean what they say?", loc="left", fontsize=8.5)
    a.legend(loc="lower right", fontsize=7, handlelength=1.5)

    bins = np.linspace(0, 1, 21)
    for pr, lbl, c in priors:
        pit = oof[f"GP-Bayes, {pr} prior|pit"].values
        h, _ = np.histogram(pit, bins=bins, density=True)
        b.stairs(h, bins, color=c, linewidth=2, label=lbl)
    b.axhline(1, color=INK2, linestyle="--", linewidth=1)
    b.set(xlim=(0, 1), ylim=(0, 2.7), ylabel="Density", xticks=[0, 0.5, 1],
          xticklabels=["0\nyoungest end", "0.5\nmiddle", "1\noldest end"])
    b.set_xlabel("Where the true date falls in its posterior (PIT)")
    b.set_title("b  Where do the true dates land?", loc="left", fontsize=8.5)

    fig.tight_layout(h_pad=1.2)
    fig.savefig(FIGS_DIR / "fig8_calibration.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
