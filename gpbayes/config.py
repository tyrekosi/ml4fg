"""Single source of fixed configuration choices across the pipeline, studies, and interface."""
from __future__ import annotations

import re
import numpy as np

# Data filtering bounds (AADR v66.p1 compatibility_HO)
LAT_BOUNDS = (25.0, 72.0)
LON_BOUNDS = (-20.0, 60.0)
DATE_BOUNDS_BP = (100.0, 10_000.0)
MIN_SNPS_ANCIENT = 20_000
MIN_SNPS_MODERN = 200_000
PASS_ASSESSMENTS = {"Pass", "PROVISIONAL_PASS", "MERGE_PASS"}

# AADR outlier suffix is a lowercase "o" after - or _ (e.g. "-o", "_o2", "-oLevant");
# matched case-sensitively so place names starting with capital O (Occitanie, Orenburg, Oise) are kept.
BAD_GROUP_RE = re.compile(r"^Ignore|outlier|contam|(?-i:[-_]o)|_lc\b", re.I)

# Ancestry features
N_PC = 10
PCS = [f"PC{k}" for k in range(1, N_PC + 1)]
GP_FEATS = ["PC1", "PC2", "PC3", "PC4", "PC5"]
QS = ["q_WHG", "q_AnatoliaN", "q_Steppe", "q_IranN"]

ANCESTRY_SOURCES = {
    "WHG": ["Luxembourg_Loschbour_Mesolithic", "France_Mesolithic", "Spain_Mesolithic"],
    "AnatoliaN": ["Turkey_N"],
    "Steppe": ["Russia_Samara_EBA_Yamnaya", "Russia_Kalmykia_EBA_Yamnaya"],
    "IranN": ["Iran_GanjDareh_N"],
}

# GP field & Bayesian inversion
GRID = np.arange(0.0, 10_001.0, 50.0)          # candidate dates, years BP (201 points)
SCALE = np.array([10.0, 10.0, 1000.0])         # lat / 10 deg, lon / 10 deg, date / 1000 y
KERNEL_SUBSAMPLE = 1500
KERNEL_SEED = 0
PRIOR_BW_KM = 500.0
PRIOR_BW_T = 250.0
PRIOR_FLOOR = 0.05

# Baselines
KNN_K = 15
KNN_SWEEP_KS = [5, 10, 15, 25, 50, 100, 150, 200]
RF_TREES = 500
RF_MIN_LEAF = 5
RF_SEED = 0

# Cross-validation splits
N_FOLDS = 5
SITE_LINK_KM = 1.0
BLOCK_WINDOW_BP = (4500.0, 5000.0)
SITE_SPLIT_SEED = 0
STUDY_SPLIT_SEED = 1

# Geographic regions
REGIONS = {
    "Britain & Ireland": ["United Kingdom", "Ireland", "Isle of Man"],
    "Iberia": ["Spain", "Portugal", "Gibraltar"],
    "W & Central Europe": [
        "France", "Germany", "Netherlands", "Belgium", "Luxembourg", "Switzerland",
        "Austria", "Czech Republic", "Czechia", "Poland", "Hungary", "Slovakia",
    ],
    "Scandinavia & Baltic": [
        "Sweden", "Norway", "Denmark", "Finland", "Estonia", "Latvia",
        "Lithuania", "Iceland", "Faroe Islands",
    ],
    "Italy & Balkans": [
        "Italy", "Croatia", "Serbia", "Bulgaria", "Romania", "Greece", "Albania",
        "Montenegro", "Bosnia and Herzegovina", "North Macedonia", "Slovenia",
        "Malta", "Kosovo",
    ],
    "E Europe & Steppe": ["Russia", "Ukraine", "Moldova", "Belarus", "Kazakhstan"],
    "Near East & Caucasus": [
        "Turkey", "Israel", "Jordan", "Lebanon", "Syria", "Iraq", "Iran",
        "Armenia", "Georgia", "Azerbaijan", "Cyprus", "Egypt",
    ],
}
COUNTRY_TO_REGION = {c: r for r, cs in REGIONS.items() for c in cs}
REGION_ORDER = list(REGIONS) + ["Other"]

PERIODS = [
    ("Mesolithic\n(>8,000 BP)", 8000.0, 10_001.0),
    ("Neolithic\n(8,000–5,000)", 5000.0, 8000.0),
    ("Steppe transition\n(5,000–4,000)", 4000.0, 5000.0),
    ("Bronze & Iron Age\n(4,000–2,000)", 2000.0, 4000.0),
    ("Historical\n(<2,000 BP)", 0.0, 2000.0),
]
