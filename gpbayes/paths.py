"""Centralized project paths, so every module and script resolves files consistently."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("GPBAYES_ROOT", Path(__file__).resolve().parents[1]))

DATA_DIR = ROOT / "data"
AADR_DIR = DATA_DIR / "aadr"
EXTERNAL_DIR = DATA_DIR / "external"
PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"

RESULTS_DIR = ROOT / "results"
FIGS_DIR = RESULTS_DIR / "figs"
VALIDATION_DIR = RESULTS_DIR / "validation"
STUDIES_RESULTS_DIR = RESULTS_DIR / "studies"
CASE_STUDIES_DIR = RESULTS_DIR / "case_studies"
WEB_RESULTS_DIR = RESULTS_DIR / "web"
DOCS_DIR = ROOT / "docs"

ANNO_PATH = AADR_DIR / "v66.p1_compatibility_HO.anno"
GENO_PATH = AADR_DIR / "v66.p1_compatibility_HO.geno"
SNP_PATH = AADR_DIR / "v66.p1_compatibility_HO.snp"

SAMPLES_PATH = PROCESSED_DIR / "samples.parquet"
FEATURES_PATH = PROCESSED_DIR / "features.parquet"
PCA_BASIS_PATH = PROCESSED_DIR / "pca_basis.npz"
P3K14C_SPD_PATH = PROCESSED_DIR / "p3k14c_spd.npz"
FOLDS_PATH = SPLITS_DIR / "folds.csv"
