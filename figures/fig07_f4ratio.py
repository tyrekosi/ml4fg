"""Appendix Figure B1: Steppe ancestry via f4-ratio over time and vs NNLS q_Steppe. Plot-only."""
from __future__ import annotations

import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from gpbayes.paths import FIGS_DIR, RESULTS_DIR
from gpbayes.plotting import CAT, INK2, REGION_COLOR, apply_style


def main() -> None:
    apply_style()
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    test = pd.read_csv(RESULTS_DIR / "f4ratio_steppe.csv")
    rho = float(spearmanr(test.alpha_steppe_f4, test.q_Steppe).statistic)

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axs[0]
    for r_ in ["W & Central Europe", "Britain & Ireland"]:
        s = test[test.region == r_].sort_values("date")
        ax.scatter(s.date, s.alpha_steppe_f4, s=6, color=REGION_COLOR[r_], alpha=0.4, linewidth=0)
        sm = s.set_index("date").alpha_steppe_f4.rolling(30, center=True, min_periods=10).median()
        ax.plot(sm.index, sm.values, color=REGION_COLOR[r_], linewidth=2, label=r_)
    ax.axhline(0, color=INK2, linewidth=1, linestyle="--")
    ax.set(xlabel="Date (years BP)", ylabel="Steppe ancestry (f4-ratio)", xlim=(8500, 0), ylim=(-0.4, 1.0),
           title="Steppe ancestry (f4-ratio) arrives ~4,800 BP, Britain ~4,400 BP")
    ax.legend(fontsize=7.5)

    ax = axs[1]
    ax.scatter(test.q_Steppe, test.alpha_steppe_f4, s=4, color=CAT[6], alpha=0.35, linewidth=0)
    ax.plot([0, 1], [0, 1], color=INK2, linewidth=1, linestyle="--")
    ax.set(xlabel="q_Steppe (our NNLS feature)", ylabel="f4-ratio estimate", xlim=(-0.05, 1), ylim=(-0.4, 1.0),
           title=f"vs our NNLS feature (ρ = {rho:.2f})")

    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig10_f4ratio_steppe.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
