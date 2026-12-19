"""Appendix Figure A2: Coverage vs date overall (pre/post floor) and by region. Plot-only."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from gpbayes.data import load_dataset
from gpbayes.paths import FIGS_DIR, RESULTS_DIR
from gpbayes.plotting import CAT, INK2, REGION_COLOR, SURF, apply_style


def main() -> None:
    apply_style()
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    dr = load_dataset()
    dr = dr[dr.set == "direct"]
    t = pd.read_csv(RESULTS_DIR / "coverage_spearman.csv")
    lo = pd.read_csv(RESULTS_DIR / "coverage_excluded_points.csv")

    r_all = t.query("subset=='analysis set (>=20k SNPs)'").rho.iloc[0]
    r_pre = t.query("subset=='before coverage floor'").rho.iloc[0]

    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.scatter(lo.date, lo.snps / 1e3, s=5, color="#b5b4ae", alpha=0.6, linewidth=0)
    ax.scatter(dr.date, dr.snps / 1e3, s=5, color=CAT[0], alpha=0.35, linewidth=0)
    ax.axhline(20, color=INK2, linewidth=1, linestyle="--")
    ax.text(10_200, 10, f"excluded (n={len(lo)})", fontsize=7.5, color=INK2, va="center", ha="left",
            bbox=dict(facecolor=SURF, edgecolor="none", pad=1))
    ax.set(xlabel="Date (years BP)", ylabel="SNPs covered (thousands)",
           title=f"Coverage vs date: Spearman ρ = {r_all:.3f} after floor, {r_pre:.3f} before")
    ax.set_xlim(10_300, -100)
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig3_coverage.png")
    plt.close(fig)

    reg = t[(t.analysis == "by region") & (t.subset != "Other")].sort_values("rho")
    se = 1.06 / np.sqrt(reg.n - 3)
    lo_, hi_ = np.tanh(np.arctanh(reg.rho) - 1.96 * se), np.tanh(np.arctanh(reg.rho) + 1.96 * se)
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    y = np.arange(len(reg))
    ax.axvline(0, color=INK2, linewidth=1)
    ax.hlines(y, lo_, hi_, color=INK2, linewidth=1.2)
    ax.scatter(reg.rho, y, s=40, color=[REGION_COLOR[r] for r in reg.subset], edgecolor=SURF, linewidth=1, zorder=3)
    ax.set_yticks(y, [f"{r} ({n})" for r, n in zip(reg.subset, reg.n)], fontsize=8)
    ax.set_xlim(-0.3, 0.3)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Spearman ρ, date vs coverage (95% CI)")
    ax.text(-0.29, len(reg) - 0.4, "older = less coverage", fontsize=7.5, color=INK2, va="center")
    ax.text(0.29, len(reg) - 0.4, "older = more coverage", fontsize=7.5, color=INK2, va="center", ha="right")
    ax.set_ylim(-0.6, len(reg) - 0.1)
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig3b_coverage_by_region.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
