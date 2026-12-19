"""Populations and modules for the qpAdm study. Analysis only: nothing here feeds GP-Bayes or the explorer's dates.

A *module* is one self-contained question: a set of targets, the source pool rotated on the left, and any
populations pinned to the right. Add a module by adding an entry to MODULES; extract.py, qpadm.R and compare.py
all read it from here (via the spec JSON that extract.py writes), so nothing else changes.

Targets are either AADR group labels (group-level fits, over the group's radiocarbon-dated genomes), the name of
another module (reuse its targets), or single genomes given as {label: AADR genetic ID}. A single genome that
also belongs to a source is taken out of that source. "consumer": True adds the user's own genome as target
"Me", read from the path in interface/local.json (git-ignored); only its fitted weights leave the machine.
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

# The report's four NNLS sources, as the same individuals (gpbayes.config.ANCESTRY_SOURCES; "Steppe" = Samara +
# Kalmykia Yamnaya). extract.py takes these from data/processed/samples.parquet.
PAPER_SOURCES = dict(ANCESTRY_SOURCES)
PAPER_MODEL = ["WHG", "AnatoliaN", "Steppe", "IranN"]

# Other reference populations, by AADR group label: usable on the right or in a rotating pool.
REFERENCES = {
    "EHG": ["Russia_Karelia_Mesolithic", "Russia_Karelia_Mesolithic_HG", "Russia_Samara_EN_Mesolithic"],
    "CHG": ["Georgia_KotiasKlde_Mesolithic", "Georgia_Satsurblia_LateUP"],
    "LevantN": ["Jordan_PPNB"],
    "NAfrica": ["Morocco_Iberomaurusian"],
}

# Pools from the old repo's rotations: "distal" for any period, "proximal" (Yamnaya as one source, with EHG and
# CHG pinned right) for the Bronze Age onward.
DISTAL = ["WHG", "EHG", "CHG", "IranN", "AnatoliaN", "LevantN", "NAfrica"]
PROXIMAL = ["WHG", "AnatoliaN", "Steppe", "IranN", "LevantN", "NAfrica"]

FEATURED = {   # the explorer's featured genomes (interface/build.py)
    "Punic Motya": "I22232.AG", "Trypillia": "VERT031.SG", "Loschbour HG": "Loschbour.DG", "LBK farmer": "Asp6.SG",
    "Yamnaya herder": "I6729.SG", "Bell Beaker": "I3255.SG", "Ötzi": "Iceman.SG", "Caucasus HG": "KK1.SG",
    "Zagros farmer": "WC1.SG", "Levant Neolithic": "KFH2.AG", "EBA Ebla": "ETM012.AG", "Phoenician": "I11794.AG",
    "Medieval Sidon": "SI-53.SG", "N African forager": "oub002.SG", "Viking": "VK483.SG",
    "Norwegian HG": "Hum2.SG", "Kura-Araxes": "I1633.SG", "Lombard-era": "SZ43.SG",
}
FEATURED_LATER = ["Punic Motya", "Trypillia", "Bell Beaker", "EBA Ebla", "Phoenician", "Medieval Sidon", "Viking",
                  "Kura-Araxes", "Lombard-era"]   # after ~5,500 BP, where the proximal pool is meaningful

MODULES = {
    # Does qpAdm, with the report's own four sources and individuals, reproduce the NNLS split?
    "neolithic": dict(
        description="Neolithic and Chalcolithic groups, modelled with the report's four NNLS sources",
        targets=[
            "Austria_N_LBK", "Germany_StuttgartMuhlhausen1_EN", "Hungary_MN_AVK", "France_Yonne_N",
            "France_GrandEst_BasRhin_MN", "Spain_EN", "Spain_MLN", "Italy_Sardinia_N", "England_N", "Scotland_N",
            "Ireland_MN", "Denmark_EN", "Germany_Niedertiefenbach_LN_Wartberg", "Bulgaria_Varna_C",
            "Romania_C_Gumelnita", "Romania_C_Bodrogkeresztur", "Turkey_C",
            # controls that are not farmers: hunter-gatherers and an Eneolithic steppe group
            "Denmark_LateMesolithic_Ertebolle", "Russia_Saratov_Eneolithic_Khvalynsk",
        ],
        pool=PAPER_MODEL, right=["EHG", "CHG", "LevantN", "NAfrica"], paper_model=PAPER_MODEL, max_sources=4,
    ),
    # The same groups with the wider distal pool: do the groups that reject every four-source model pass here?
    "neolithic_distal": dict(
        description="The Neolithic groups again, rotating the seven-population distal pool",
        targets="neolithic", pool=DISTAL, right=[], paper_model=None, max_sources=3,
    ),
    # Robustness: the report's four sources again, refitted with each right-hand population dropped in turn.
    "neolithic_outgroups": dict(
        description="The Neolithic groups with the report's sources, leaving out one right-hand population at a time",
        targets="neolithic", pool=PAPER_MODEL, right=["EHG", "CHG", "LevantN", "NAfrica"], paper_model=PAPER_MODEL,
        max_sources=4, leave_one_out_right=True,
    ),
    # Bronze and Iron Age groups with the proximal pool (Yamnaya as one source).
    "bronze_iron": dict(
        description="Bronze and Iron Age groups, rotating the proximal pool (Yamnaya as one source)",
        targets=[
            "Czechia_EBA_CordedWare", "Czechia_BellBeaker", "England_BellBeaker", "Czechia_EBA_Unetice",
            "Spain_EBA", "Italy_Sardinia_EBA", "Greece_Crete_HgCharalambos_EMBA", "Israel_MLBA", "Israel_Phoenician", "Lebanon_MBA",
            "Italy_Tuscany_IA_a_IA_b_Etruscan", "Italy_Sicily_IA_b_Punic", "Tunisia_Punic",
            "Italy_Lazio_ImperialRoman_Roman", "Serbia_ImperialRoman", "Ukraine_Eneolithic_Trypillia",
        ],
        pool=PROXIMAL, right=["EHG", "CHG"], paper_model=PAPER_MODEL, max_sources=4,
    ),
    # Single genomes: the explorer's featured genomes and the user's own.
    "featured_distal": dict(
        description="The explorer's featured genomes (and the user's own), one at a time, distal pool",
        targets=FEATURED, consumer=True, pool=DISTAL, right=[], paper_model=None, max_sources=3,
    ),
    "featured_proximal": dict(
        description="Featured genomes after ~5,500 BP (and the user's own), proximal pool",
        targets={k: FEATURED[k] for k in FEATURED_LATER}, consumer=True, pool=PROXIMAL, right=["EHG", "CHG"],
        paper_model=PAPER_MODEL, max_sources=4,
    ),
}

# Acceptance rule used throughout (as in the old runs): p > 0.05 and every weight within [0, 1].
P_ACCEPT = 0.05
