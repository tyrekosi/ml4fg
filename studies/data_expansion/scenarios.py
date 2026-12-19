"""How many radiocarbon-dated training genomes each data-expansion option would add. Analysis only.

    python studies/data_expansion/scenarios.py

Reruns the report's filter cascade (pipeline/01_data.py) on AADR annotation files, changing one thing at a time:
the SNP threshold, the panel whose coverage is counted (Compatibility_HO vs 1240K), the geographic box, and the
relatives rule. Needs only the .anno files (no genotypes), so it answers "is the download worth it?" first.

Writes results/studies/data_expansion/scenarios.csv and new_by_region_period.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipeline"))
from gpbayes.config import BAD_GROUP_RE, DATE_BOUNDS_BP, LAT_BOUNDS, LON_BOUNDS, MIN_SNPS_ANCIENT, PASS_ASSESSMENTS  # noqa: E402
from gpbayes.paths import ANNO_PATH, RESULTS_DIR, SAMPLES_PATH  # noqa: E402

OUT = RESULTS_DIR / "studies" / "data_expansion"
# column positions shared by the v66 .anno files; snps_* are autosomal SNPs hit on each panel
COLS = {0: "gid", 2: "iid", 9: "method", 10: "date", 14: "group", 16: "country", 17: "lat", 18: "lon",
        26: "snps_1240k", 29: "snps_ho", 31: "relatives", 47: "assess"}


def load(path: Path) -> pd.DataFrame:
    a = pd.read_csv(path, sep="\t", low_memory=False, dtype=str)
    d = a.iloc[:, list(COLS)].copy()
    d.columns = list(COLS.values())
    for c in ("date", "lat", "lon", "snps_1240k", "snps_ho"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["is_direct"] = d.method.str.startswith("Direct", na=False)
    d["ok"] = (d.assess.str.strip().isin(PASS_ASSESSMENTS) & ~d.group.fillna("").str.contains(BAD_GROUP_RE)
               & d.date.between(*DATE_BOUNDS_BP))
    return d


def drop_relatives(d: pd.DataFrame, snps: str) -> pd.DataFrame:
    d = d.sort_values(snps, ascending=False)
    kept, dropped = set(), set()
    for iid, rel in zip(d.iid, d.relatives.fillna("..")):
        if iid in dropped:
            continue
        kept.add(iid)
        for r in rel.split(";"):
            parts = r.split(":")
            if parts[0].strip().startswith("1"):
                dropped.update(o.strip() for o in parts[1:] if o.strip() and o.strip() != iid and o.strip() not in kept)
    return d[~d.iid.isin(dropped)]


def cascade(d: pd.DataFrame, snps="snps_ho", min_snps=MIN_SNPS_ANCIENT, box=True, relatives=True) -> pd.DataFrame:
    x = d[d.ok & d.is_direct]
    if box:
        x = x[x.lat.between(*LAT_BOUNDS) & x.lon.between(*LON_BOUNDS)]
    x = x[x[snps] >= min_snps].sort_values(snps, ascending=False).drop_duplicates("iid")
    return drop_relatives(x, snps) if relatives else x


def region(lat, lon):
    if lat < 37 and lon < 12: return "N Africa / Iberia S"
    if lon > 40: return "Caucasus / Iran / Central Asia"
    if lat < 42 and lon > 26: return "Anatolia / Levant"
    if lat >= 54 and lon < 32: return "N Europe / Baltic"
    if lon >= 32: return "Steppe / E Europe"
    if lon < 5: return "W Europe / British Isles"
    if lat < 46: return "Mediterranean (It, Balkans)"
    return "Central Europe"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ho = load(ANNO_PATH)
    k = load(ANNO_PATH.with_name(ANNO_PATH.name.replace("compatibility_HO", "1240K")))
    base = cascade(ho)
    ref = set(pd.read_parquet(SAMPLES_PATH).query("set == 'direct'").gid)
    print(f"baseline reproduces the report: {len(base)} (report: {len(ref)}; overlap {len(set(base.gid) & ref)})")

    sc = [("report: HO panel, >= 20k SNPs, W Eurasia, no 1st-degree relatives", cascade(ho))]
    for m in (10_000, 5_000):
        sc.append((f"HO panel, >= {m // 1000}k SNPs", cascade(ho, min_snps=m)))
    sc.append(("1240K coverage counted, >= 20k (needs 1240K genotypes)", cascade(k, snps="snps_1240k")))
    sc.append(("HO panel, keep relatives", cascade(ho, relatives=False)))
    sc.append(("HO panel, whole world", cascade(ho, box=False)))
    sc.append(("everything: 1240K, >= 10k, whole world, keep relatives",
               cascade(k, snps="snps_1240k", min_snps=10_000, box=False, relatives=False)))
    rows = [dict(scenario=n, n_direct=len(x), added=len(set(x.gid) - set(base.gid)),
                 sites=x.assign(s=x.lat.round(2).astype(str) + x.lon.round(2).astype(str)).s.nunique()) for n, x in sc]
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "scenarios.csv", index=False)
    print(out.to_string(index=False))

    # where the cheapest real gain (HO panel, >= 10k SNPs) lands, by region and millennium
    new = cascade(ho, min_snps=10_000)
    new = new[~new.gid.isin(base.gid)]
    tab = []
    for name, x in (("report", base), ("added at >= 10k", new)):
        x = x.assign(region=[region(a, b) for a, b in zip(x.lat, x.lon)], kyr=(x.date // 1000).astype(int))
        tab.append(x.groupby(["region", "kyr"]).size().rename(name))
    t = pd.concat(tab, axis=1).fillna(0).astype(int)
    t["gain_%"] = (100 * t["added at >= 10k"] / t["report"].clip(lower=1)).round(0)
    t.to_csv(OUT / "new_by_region_period.csv")


if __name__ == "__main__":
    main()
