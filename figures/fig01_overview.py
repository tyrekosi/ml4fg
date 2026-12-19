"""Figure 1: GP-Bayes in three steps for one held-out genome (Motya, Sicily). Plot-only."""
from __future__ import annotations

import pickle
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

from gpbayes.config import GRID
from gpbayes.paths import CASE_STUDIES_DIR, FIGS_DIR


def main() -> None:
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    mpl.rcdefaults()
    with open(CASE_STUDIES_DIR / "walk_motya.pkl", "rb") as fh:
        m = pickle.load(fh)
    with open(CASE_STUDIES_DIR / "walk_cache.pkl", "rb") as fh:
        c = pickle.load(fh)

    i = c["te"].index[c["te"].gid == "I22232.AG"][0]
    tr = c["tr"]
    mu, sd, y = m["mu"][:, 0], m["sd"][:, 0], m["y"][0]

    fig = plt.figure(figsize=(11, 3))
    ax = [
        fig.add_axes([0.05, 0.15, 0.22, 0.72]),
        fig.add_axes([0.44, 0.15, 0.22, 0.72]),
        fig.add_axes([0.76, 0.15, 0.22, 0.72]),
    ]
    cax = fig.add_axes([0.28, 0.15, 0.008, 0.72])

    sc = ax[0].scatter(tr.lon, tr.lat, c=tr.date, s=4, cmap="viridis_r")
    ax[0].plot(m["lon"], m["lat"], "r*", ms=14, mec="k")
    ax[0].set(xlabel="longitude", ylabel="latitude", xlim=(-12, 55), ylim=(28, 70))
    fig.colorbar(sc, cax=cax, label="date (BP)")

    ax[1].fill_between(GRID, mu - 2 * sd, mu + 2 * sd, alpha=0.3)
    ax[1].plot(GRID, mu, label="expected here")
    ax[1].axhline(y, color="r", ls="--", label="this genome")
    ax[1].set(xlim=(10_000, 0), xticks=[10_000, 5000, 0], yticks=[], xlabel="date (BP)", ylabel="PC1")
    ax[1].legend(fontsize=8, loc="lower right")

    ax[2].plot(GRID, c["Ps"][i], label="spatial prior")
    ax[2].plot(GRID, c["Pf"][i], ":", color="gray", label="flat prior")
    ax[2].axvline(m["date"], color="k", lw=1, label="true date")
    ax[2].set(
        xlim=(10_000, 0),
        xticks=[10_000, 5000, 0],
        ylim=(0, 1.45 * max(c["Ps"][i].max(), c["Pf"][i].max())),
        xlabel="date (BP)",
        ylabel="p(date)",
        yticks=[],
    )
    ax[2].legend(fontsize=7, loc="upper left", handlelength=1.5)

    for k, a in enumerate(ax, 1):
        a.set_title(str(k), fontsize=14, fontweight="bold")
    for x in (0.39, 0.71):
        fig.text(x, 0.51, "→", fontsize=24, ha="center", va="center")

    fig.savefig(FIGS_DIR / "fig1_overview.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
