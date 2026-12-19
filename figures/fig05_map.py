"""Appendix Figure A1: Map of direct-dated individuals coloured by date. Plot-only."""
from __future__ import annotations

import pandas as pd
import matplotlib.pyplot as plt

from gpbayes.data import load_dataset
from gpbayes.paths import FIGS_DIR, FOLDS_PATH
from gpbayes.plotting import SEQ, SURF, apply_style


def main() -> None:
    apply_style()
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    dr = load_dataset()
    dr = dr[dr.set == "direct"].sort_values("date")
    n_sites = pd.read_csv(FOLDS_PATH)["site"].nunique()

    fig, ax = plt.subplots(figsize=(6.5, 4))
    sc = ax.scatter(dr.lon, dr.lat, c=dr.date, cmap=SEQ, s=9, vmin=0, vmax=10_000, edgecolor=SURF, linewidth=0.3)
    cb = fig.colorbar(sc, ax=ax, shrink=0.8)
    cb.set_label("Date (years BP)")
    cb.outline.set_visible(False)
    ax.set(xlabel="Longitude", ylabel="Latitude", title=f"Direct-dated individuals ({n_sites:,} sites)")
    ax.set_aspect(1.3)
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig2_map.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
