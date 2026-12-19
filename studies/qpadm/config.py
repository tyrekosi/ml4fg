"""Populations and modules for the qpAdm study. Analysis only: nothing here feeds GP-Bayes or the explorer's dates.

A *module* is one self-contained question: a set of target populations, the source pool rotated on the left,
and any populations pinned to the right. Add a module by adding an entry to MODULES; extract.py, qpadm.R and
compare.py all read it from here (via the spec JSON that extract.py writes), so nothing else changes.
"""
from __future__ import annotations

from gpbayes.config import ANCESTRY_SOURCES

# Fixed outgroups ("right"), as in the old repo's qpAdm runs (src/11_qpadm.R): AADR group labels.
OUTGROUPS = {
    "Mbuti": ["Mbuti"],
    "Mota": ["Ethiopia_MotaCave_4500BP"],
    "UstIshim": ["Russia_UstIshim_IUP"],
    "Kostenki": ["Russia_Kostenki_UP"],
    "MA1": ["Russia_Malta_UP"],
    "Han": ["Han"],
    "Papuan": ["Papuan"],
    "Karitiana": ["Karitiana"],
}

# Extra reference populations that can sit on the right (or join a rotating pool in later modules).
REFERENCES = {
    "EHG": ["Russia_Karelia_Mesolithic", "Russia_Karelia_Mesolithic_HG", "Russia_Samara_EN_Mesolithic"],
    "CHG": ["Georgia_KotiasKlde_Mesolithic", "Georgia_Satsurblia_LateUP"],
    "LevantN": ["Jordan_PPNB"],
    "NAfrica": ["Morocco_Iberomaurusian"],
}

# The report's four NNLS sources, with the same individuals (gpbayes.config.ANCESTRY_SOURCES).
# Name kept as "Steppe" to match the q_Steppe column; these are the Samara + Kalmykia Yamnaya.
PAPER_SOURCES = dict(ANCESTRY_SOURCES)
PAPER_MODEL = ["WHG", "AnatoliaN", "Steppe", "IranN"]

MODULES = {
    # Neolithic: does qpAdm, with the report's own four sources, reproduce the NNLS split? The report notes the
    # NNLS gives European farmers ~20% steppe where f4-ratios give ~8%; qpAdm says whether they need any.
    "neolithic": dict(
        description="Neolithic and Chalcolithic groups, modelled with the report's four NNLS sources",
        # targets: AADR group labels; individuals are the radiocarbon-dated genomes the NNLS means are taken over
        targets=[
            "Austria_N_LBK", "Germany_StuttgartMuhlhausen1_EN", "Hungary_MN_AVK", "France_Yonne_N",
            "France_GrandEst_BasRhin_MN", "Spain_EN", "Spain_MLN", "Italy_Sardinia_N", "England_N", "Scotland_N",
            "Ireland_MN", "Denmark_EN", "Germany_Niedertiefenbach_LN_Wartberg", "Bulgaria_Varna_C",
            "Romania_C_Gumelnita", "Romania_C_Bodrogkeresztur", "Turkey_C",
            # controls that are not farmers: hunter-gatherers and an Eneolithic steppe group
            "Denmark_LateMesolithic_Ertebolle", "Russia_Saratov_Eneolithic_Khvalynsk",
        ],
        pool=PAPER_MODEL,                      # every non-empty subset is tried; unused pool members go right
        right=["EHG", "CHG", "LevantN", "NAfrica"],
        paper_model=PAPER_MODEL,
    ),
}

# Acceptance rule used throughout (as in the old runs): p > 0.05 and every weight within [0, 1].
P_ACCEPT = 0.05
