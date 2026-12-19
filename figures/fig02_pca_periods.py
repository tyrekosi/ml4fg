"""Figure 2: Ancient individuals projected onto present-day West Eurasian PCA, split by period. Plot-only."""
from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

from gpbayes.data import load_dataset
from gpbayes.paths import FIGS_DIR
from gpbayes.plotting import CAT, INK, INK2, apply_style

PER = [
    ("Mesolithic", 8000, 10_001),
    ("Neolithic", 5000, 8000),
    ("Steppe transition", 4000, 5000),
    ("Bronze & Iron Age", 2000, 4000),
    ("Historical", 0, 2000),
]


def _hdr_level(kde, pts, frac):
    return np.quantile(kde(pts.T), 1.0 - frac)


def main() -> None:
    apply_style()
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    d = load_dataset()
    anc, ctx, mod = d[d.set == "direct"], d[d.set == "context"], d[d.set == "modern"]

    xl = (anc.PC1.quantile(0.002) - 5, anc.PC1.quantile(0.998) + 5)
    yl = (anc.PC2.quantile(0.002) - 5, anc.PC2.quantile(0.998) + 5)
    yb = (yl[0], anc.PC2.max() + 6)
    gx, gy = np.mgrid[xl[0]:xl[1]:200j, yl[0]:yl[1]:200j]
    G = np.vstack([gx.ravel(), gy.ravel()])

    fig, axs = plt.subplots(1, 5, figsize=(7.2, 2.3), sharex=True, sharey=True)
    for ax, (name, lo, hi) in zip(axs, PER):
        x = anc[(anc.date >= lo) & (anc.date < hi)]
        c = ctx[(ctx.date >= lo) & (ctx.date < hi)]
        ax.scatter(mod.PC1, mod.PC2, s=1.2, color="#d6d5cf", linewidth=0)
        ax.scatter(c.PC1, c.PC2, s=3, facecolor="none", edgecolor="#9dbbe3", linewidth=0.4)
        ax.scatter(x.PC1, x.PC2, s=2.5, color=CAT[0], alpha=0.75, linewidth=0)
        pts = x[["PC1", "PC2"]].values
        kde = gaussian_kde(pts.T, bw_method=0.35)
        Z = kde(G).reshape(gx.shape)
        ax.contour(gx, gy, Z, levels=[_hdr_level(kde, pts, 0.5)], colors=INK, linewidths=0.9)
        rng = f">{lo:,}" if hi > 10_000 else (f"<{hi:,}" if lo == 0 else f"{hi:,}–{lo:,}")
        ax.set_title(f"{name}\n{rng} BP", fontsize=7.2, pad=10)
        ax.text(0.5, 1.015, f"n = {len(x):,} (+{len(c):,})", transform=ax.transAxes,
                ha="center", va="bottom", fontsize=6, color=INK2)
        ax.set(xlim=xl, ylim=yb)
        ax.tick_params(labelsize=5.5)

    axs[0].set_ylabel("PC2", fontsize=8)
    axs[2].set_xlabel("PC1", fontsize=7.5)
    H = [
        Line2D([], [], marker="o", ls="", color="#d6d5cf", ms=3),
        Line2D([], [], marker="o", ls="", color=CAT[0], ms=3),
        Line2D([], [], marker="o", ls="", mfc="none", mec="#9dbbe3", ms=3.5),
        Line2D([], [], color=INK, lw=0.9),
    ]
    fig.legend(
        H, ["present-day", "¹⁴C-dated (training)", "context-dated", "densest half of ¹⁴C-dated"],
        loc="lower center", ncol=4, fontsize=6.5, frameon=False,
        handletextpad=0.2, columnspacing=1.2, bbox_to_anchor=(0.55, 0.0),
    )
    fig.tight_layout(w_pad=0.3, rect=(0, 0.07, 1, 1))
    fig.savefig(FIGS_DIR / "fig4b_pca_periods.png", dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    main()
