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

from pathlib import Path

from gpbayes.config import ANCESTRY_SOURCES

# Genotype panels. The HO compatibility set is the report's; 1240K carries the same ancient individuals at
# 4.5x the positions, but only 249 of the report's 2,014 present-day basis genomes (the Human Origins array
# measures HO positions only), so it is used for qpAdm, not for the PCA basis. HO positions are a subset of
# 1240K, so a module can be re-run on either panel and compared.
AADR = Path(__file__).resolve().parents[2] / "data" / "aadr"
PANELS = {
    "HO": dict(prefix=AADR / "v66.p1_compatibility_HO", anno=AADR / "v66.p1_compatibility_HO.anno"),
    "1240K": dict(prefix=AADR / "v66.p1_1240K", anno=AADR / "v66.p1_1240K.anno"),
}
DEFAULT_PANEL = "HO"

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
    # for the Levant modules
    "Natufian": ["Israel_Natufian"],
    "Yoruba": ["Yoruba"],                       # proxy for sub-Saharan African ancestry
    "LevantBA": ["Lebanon_MBA", "Israel_MLBA"],
    "AnatoliaBA": ["Turkey_MLBA"],
    "IranChL": ["Iran_SehGabi_C"],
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

LEVANT_MODERN = ["Lebanese", "Lebanese_Christian", "Lebanese_Muslim", "Druze", "Syrian", "Palestinian", "Jordanian"]
LEVANT_TARGETS = {k: FEATURED[k] for k in ("Phoenician", "EBA Ebla", "Medieval Sidon")} | {"groups": LEVANT_MODERN + ["Lebanon_MBA", "Israel_MLBA"]}

LEBANESE_CONTROLS = {f"Lebanese {g.split('.')[0]}": g for g in (
    "Lebanon1.HO", "Lebanon3.HO", "Lebanon5.HO", "Lebanon7.HO", "Lebanese1AQ127.HO", "Lebanese4AQ115.HO",
    "Lebanese8AS15.HO", "Lebanese2AQ121.HO", "Lebanese7AR20.HO", "Lebanese11AS14.HO")}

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
    # The Levant, distal: Natufians as their own source (Levant N = PPNB already carries Anatolian-farmer-like
    # ancestry), a Yoruba proxy for African ancestry, and Taforalt/WHG/EHG on the right to tell Natufian from
    # Anatolian farmer. Present-day Levantine populations run under the same model, as a yardstick.
    "levant": dict(
        description="Levantine genomes and present-day populations, distal pool with Natufians",
        targets=LEVANT_TARGETS, consumer=True,
        pool=["Natufian", "LevantN", "AnatoliaN", "IranN", "CHG", "Steppe", "Yoruba"],
        right=["WHG", "EHG", "NAfrica"], paper_model=None, max_sources=4,
    ),
    # The Levant, proximal: Bronze Age sources, with the distal populations on the right.
    "levant_proximal": dict(
        description="Present-day Levantine populations, Bronze Age sources",
        targets={k: v for k, v in LEVANT_TARGETS.items() if k not in ("Phoenician", "EBA Ebla")} | {"groups": LEVANT_MODERN},
        consumer=True, pool=["LevantBA", "AnatoliaBA", "IranChL", "Steppe", "Yoruba"],
        right=["WHG", "EHG", "CHG", "NAfrica", "Natufian", "AnatoliaN", "IranN"], paper_model=None, max_sources=4,
    ),
    # Control for the user's genome: single present-day Lebanese genomes, each fitted twice under the "levant"
    # model, once on all their SNPs and once masked to exactly the SNPs the user's consumer file has. If masking
    # alone moves them towards the user's result, the difference is the SNP subset, not a platform effect.
    "levant_control": dict(
        description="Present-day Lebanese individuals, all SNPs vs masked to the user's SNPs, Levant distal pool",
        targets=LEBANESE_CONTROLS, consumer=True, mask_copies=True,
        pool=["Natufian", "LevantN", "AnatoliaN", "IranN", "CHG", "Steppe", "Yoruba"],
        right=["WHG", "EHG", "NAfrica"], paper_model=None, max_sources=4,
    ),
    # The same Levant question on the 1240K panel: ~6x the SNPs for a consumer genome, so much tighter weights.
    "levant_1240k": dict(
        description="The Levant distal module re-run on the 1240K panel", panel="1240K",
        targets=LEVANT_TARGETS, consumer=True,
        pool=["Natufian", "LevantN", "AnatoliaN", "IranN", "CHG", "Steppe", "Yoruba"],
        right=["WHG", "EHG", "NAfrica"], paper_model=None, max_sources=4,
    ),
    "levant_control_1240k": dict(
        description="The masked-SNP Lebanese control on the 1240K panel", panel="1240K",
        targets=LEBANESE_CONTROLS, consumer=True, mask_copies=True,
        pool=["Natufian", "LevantN", "AnatoliaN", "IranN", "CHG", "Steppe", "Yoruba"],
        right=["WHG", "EHG", "NAfrica"], paper_model=None, max_sources=4,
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
