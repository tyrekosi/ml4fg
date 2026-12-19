"""GP-Bayes: date an ancient genome by inverting a spatiotemporal Gaussian-process ancestry field."""
from .config import GP_FEATS, GRID, PCS, QS, SCALE
from .data import load_dataset
from .field import GPBayes, kernel_scales, learn_kernel
from .paths import ROOT
from .posterior import metrics, posterior, summarize

__all__ = [
    "ROOT",
    "GRID",
    "GP_FEATS",
    "PCS",
    "QS",
    "SCALE",
    "load_dataset",
    "learn_kernel",
    "kernel_scales",
    "GPBayes",
    "posterior",
    "summarize",
    "metrics",
]
