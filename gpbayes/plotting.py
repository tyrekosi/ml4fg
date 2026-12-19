"""Shared matplotlib styling defaults for plot-only figure scripts."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import REGION_ORDER

CAT = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]
SEQ = plt.get_cmap("viridis_r")
INK, INK2, GRID_COLOR, SURF = "#000000", "#404040", "#d9d9d9", "#ffffff"
REGION_COLOR = dict(zip(REGION_ORDER, CAT))
REGION_COLOR["Other"] = "#a3a29c"


def apply_style() -> None:
    matplotlib.rcdefaults()
    plt.rcParams.update({"savefig.dpi": 200})
