"""Step 01: Filter AADR v66.p1 compatibility_HO into analysis sets + attrition and summary tables.

Outputs:
  data/processed/samples.parquet   retained direct, context, and modern individuals
  results/attrition.csv            filter cascade counts (Table A1)
  results/aadr_summary.csv         top-level AADR counts quoted in Intro / Data / Appendix A
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from gpbayes.config import (
    BAD_GROUP_RE,
    DATE_BOUNDS_BP,
    LAT_BOUNDS,
    LON_BOUNDS,
    MIN_SNPS_ANCIENT,
    MIN_SNPS_MODERN,
    PASS_ASSESSMENTS,
)
from gpbayes.paths import ANNO_PATH, PROCESSED_DIR, RESULTS_DIR, SAMPLES_PATH, SNP_PATH

COLS = {
    0: "gid", 2: "iid", 9: "method", 10: "date", 11: "date_sd", 12: "full_date",
    14: "group", 15: "locality", 16: "country", 17: "lat", 18: "lon",
    21: "dtype", 29: "snps", 31: "relatives", 47: "assess",
}


def load_anno() -> pd.DataFrame:
    a = pd.read_csv(ANNO_PATH, sep="\t", low_memory=False, dtype=str)
    d = a.iloc[:, list(COLS)].copy()
    d.columns = list(COLS.values())
    d["row"] = np.arange(len(d))
    for c in ("date", "date_sd", "lat", "lon", "snps"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["is_direct"] = d.method.str.startswith("Direct", na=False)
    d["is_context"] = d.method.str.startswith("Context", na=False)
    d["is_modern"] = d.method.str.startswith("Modern", na=False)
    d["assess_pass"] = d.assess.str.strip().isin(PASS_ASSESSMENTS)
    d["bad_group"] = d.group.fillna("").str.contains(BAD_GROUP_RE)
    d["in_box"] = d.lat.between(*LAT_BOUNDS) & d.lon.between(*LON_BOUNDS)
    return d


def drop_relatives(d: pd.DataFrame) -> pd.DataFrame:
    """Keep the highest-coverage member of each first-degree relationship."""
    d = d.sort_values("snps", ascending=False)
    kept, dropped = set(), set()
    for iid, rel in zip(d.iid, d.relatives.fillna("..")):
        if iid in dropped:
            continue
        kept.add(iid)
        for r in rel.split(";"):
            parts = r.split(":")
            if parts[0].strip().startswith("1"):
                for other in parts[1:]:
                    other = other.strip()
                    if other and other != iid and other not in kept:
                        dropped.add(other)
    return d[~d.iid.isin(dropped)]


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    d = load_anno()
    snp_chr = pd.read_csv(SNP_PATH, sep=r"\s+", header=None, usecols=[1]).iloc[:, 0].astype(str)
    autosomal_snps = int(snp_chr.isin([str(i) for i in range(1, 23)]).sum())

    anc_all = d[~d.is_modern & (d.date > 0)]
    anc_dedup = anc_all.drop_duplicates("iid")
    ancient_unique_n = len(anc_dedup)
    ancient_nondirect_pct = 100.0 * float((~anc_dedup.is_direct).mean())

    rows = [("AADR v66 compatibility_HO, all entries", len(d))]
    anc = anc_all
    rows.append(("Ancient (date > 0)", len(anc)))
    anc = anc[anc.in_box]
    rows.append((f"West Eurasia (lat ({int(LAT_BOUNDS[0])}, {int(LAT_BOUNDS[1])}), lon ({int(LON_BOUNDS[0])}, {int(LON_BOUNDS[1])}))", len(anc)))
    anc = anc[anc.date.between(*DATE_BOUNDS_BP)]
    rows.append((f"Holocene ({int(DATE_BOUNDS_BP[0])}-{int(DATE_BOUNDS_BP[1])} BP)", len(anc)))
    anc = anc[anc.assess_pass]
    rows.append(("QC assessment = PASS", len(anc)))
    anc = anc[~anc.bad_group]
    rows.append(("Not Ignore_/outlier/contaminated group", len(anc)))
    anc = anc[anc.snps >= MIN_SNPS_ANCIENT]
    rows.append((f">= {MIN_SNPS_ANCIENT:,} SNPs covered", len(anc)))
    anc = anc.sort_values("snps", ascending=False).drop_duplicates("iid")
    rows.append(("One entry per individual", len(anc)))
    anc = drop_relatives(anc)
    rows.append(("Drop 1st-degree relatives", len(anc)))

    direct = anc[anc.is_direct].assign(set="direct")
    context = anc[anc.is_context].assign(set="context")
    other_dating_n = len(anc) - len(direct) - len(context)
    rows.append(("  -> direct 14C dated (train/test)", len(direct)))
    rows.append(("  -> context dated (application set)", len(context)))

    mod = d[d.is_modern & d.in_box & d.assess_pass & ~d.bad_group & (d.snps >= MIN_SNPS_MODERN)]
    mod = mod.drop_duplicates("iid").assign(set="modern")
    rows.append(("Present-day West Eurasians (PCA basis, >=200k SNPs)", len(mod)))

    att = pd.DataFrame(rows, columns=["step", "n"])
    att.to_csv(RESULTS_DIR / "attrition.csv", index=False)

    summary = pd.DataFrame([
        ("ancient_unique_n", ancient_unique_n),
        ("ancient_nondirect_pct", ancient_nondirect_pct),
        ("autosomal_snps", autosomal_snps),
        ("other_dating_n", other_dating_n),
    ], columns=["key", "value"])
    summary.to_csv(RESULTS_DIR / "aadr_summary.csv", index=False)

    out = pd.concat([direct, context, mod])
    out["n_sites"] = out.groupby("locality").iid.transform("size")
    out.to_parquet(SAMPLES_PATH)
    print(att.to_string(index=False))
    print("\nSummary:\n", summary.to_string(index=False))


if __name__ == "__main__":
    main()
