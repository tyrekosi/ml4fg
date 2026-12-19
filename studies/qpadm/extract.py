"""Step 1 of the qpAdm study: export one module's individuals from AADR to EIGENSTRAT, plus a spec for qpadm.R.

    python studies/qpadm/extract.py neolithic

Who goes in:
  outgroups and references  AADR group labels from config.py (FAIL/CRITICAL individuals dropped)
  the report's four sources the individuals the NNLS used (data/processed/samples.parquet, groups in
                            gpbayes.config.ANCESTRY_SOURCES), so qpAdm and NNLS share their reference people
  group targets             the radiocarbon-dated genomes of each target group, i.e. exactly the individuals
                            whose NNLS proportions compare.py averages (present-day groups: the PCA panel)
  single-genome targets     one AADR individual each, under its own label (and removed from any source)
  "Me"                      if the module asks for it: the consumer genome in interface/local.json, called on the
                            HO SNPs (strand-ambiguous SNPs dropped), written only to the git-ignored data/qpadm/

Writes data/qpadm/<module>.{geno,snp,ind} (autosomes, 9 = missing) and data/qpadm/<module>.json.
Needs the raw AADR files in data/aadr/ (see data/README.md).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config as C  # noqa: E402

from gpbayes.consumer import AMBIGUOUS, read_consumer  # noqa: E402
from gpbayes.paths import DATA_DIR, ROOT, SAMPLES_PATH  # noqa: E402

OUT = DATA_DIR / "qpadm"


def part(prefix: Path, ext: str) -> Path:
    """prefix + extension. Path.with_suffix is wrong here: AADR names contain dots (v66.p1_1240K)."""
    return prefix.with_name(prefix.name + ext)


def read_panel(prefix: Path, rows: np.ndarray) -> np.ndarray:
    """Genotypes for the given rows of any packed TGENO file (2 bits per SNP, 3 = missing)."""
    geno = part(prefix, ".geno")
    with open(geno, "rb") as fh:
        hdr = fh.read(48).split(b"\0")[0].split()
    assert hdr[0] == b"TGENO", f"{geno} is not packed TGENO"
    nind, nsnp = int(hdr[1]), int(hdr[2])
    rowlen = max(48, -(-nsnp // 4))
    mm = np.memmap(geno, dtype=np.uint8, mode="r", offset=48, shape=(nind, rowlen))
    packed = np.asarray(mm[np.sort(rows)])[np.argsort(np.argsort(rows))]
    g = np.empty((len(rows), rowlen * 4), dtype=np.uint8)
    for k, shift in enumerate((6, 4, 2, 0)):
        g[:, k::4] = (packed >> shift) & 3
    return g[:, :nsnp]


def targets_of(module: dict) -> tuple[list[str], dict[str, str]]:
    """(group targets, {label: gid} single-genome targets)."""
    t = module["targets"]
    if isinstance(t, str):
        return targets_of(C.MODULES[t])
    if isinstance(t, dict):   # single genomes, plus optional group targets under "groups"
        t = dict(t)
        return list(t.pop("groups", [])), t
    return list(t), {}


def individuals(module: dict) -> pd.DataFrame:
    """One row per AADR individual: gid, row in the AADR files, population label."""
    groups, singles = targets_of(module)
    panel = C.PANELS[module.get("panel", C.DEFAULT_PANEL)]
    anno = pd.read_csv(panel["anno"], sep="\t", dtype=str, usecols=[0, 14, 47], low_memory=False)
    anno.columns = ["gid", "group", "assess"]
    # rows are positions in the panel's own .ind, which differ between panels
    ind = pd.read_csv(part(panel["prefix"], ".ind"), sep=r"\s+", header=None, usecols=[0], names=["gid"], dtype=str)
    gid_row = {g: i for i, g in enumerate(ind.gid)}
    anno = anno[anno.gid.isin(gid_row) & ~anno.assess.str.contains("FAIL|CRITICAL", na=False)]
    anno["row"] = anno.gid.map(gid_row)

    refs = [p for p in module["pool"] + module["right"] if p in C.REFERENCES]
    fixed = {**C.OUTGROUPS, **{p: C.REFERENCES[p] for p in refs}}
    g2p = {g: p for p, gs in fixed.items() for g in gs}
    parts = [anno[anno.group.isin(g2p)].assign(pop=lambda x: x.group.map(g2p))[["gid", "row", "pop"]]]

    s = pd.read_parquet(SAMPLES_PATH)
    for name in module["pool"] + module["right"]:   # the report's sources: the NNLS reference individuals
        if name in C.PAPER_SOURCES:
            sel = s[s.group.isin(C.PAPER_SOURCES[name]) & s.gid.isin(gid_row)]
            parts.append(pd.DataFrame(dict(gid=sel.gid, row=sel.gid.map(gid_row), pop=name)))
    tg = s[s.set.isin(["direct", "modern"]) & s.group.isin(groups) & s.gid.isin(gid_row)]
    parts.append(pd.DataFrame(dict(gid=tg.gid, row=tg.gid.map(gid_row), pop=tg.group)))

    ind = pd.concat(parts, ignore_index=True)
    ind = ind[~ind.gid.isin(singles.values())]       # a single-genome target leaves any source it was in
    ind = pd.concat([ind, pd.DataFrame(dict(gid=list(singles.values()),
                                            row=[gid_row[g] for g in singles.values()],
                                            pop=list(singles.values())))], ignore_index=True)
    dup = ind.gid.duplicated(keep=False)
    if dup.any():
        raise ValueError(f"individuals in more than one population: {sorted(ind.gid[dup].unique())[:10]}")
    return ind


def consumer_column(snp: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """The user's genome as EIGENSTRAT codes (copies of the .snp file's first allele; 9 = missing)."""
    cfg = json.loads((ROOT / "interface" / "local.json").read_text())
    df = read_consumer(cfg["default_file"])
    idx = pd.Series(np.arange(len(snp)), index=snp.id.values)
    j = df.rsid.map(idx)
    hit = j.notna().values
    j = j[hit].astype(int).values
    g1, g2 = df.g1.values[hit], df.g2.values[hit]
    a1, a2 = snp.a1.values[j], snp.a2.values[j]
    amb = np.array([frozenset((x, y)) in AMBIGUOUS for x, y in zip(a1, a2)])
    ok = ((g1 == a1) | (g1 == a2)) & ((g2 == a1) | (g2 == a2)) & ~amb
    col = np.full(len(snp), 9, np.uint8)
    col[j[ok]] = (g1[ok] == a1[ok]).astype(np.uint8) + (g2[ok] == a1[ok]).astype(np.uint8)
    return col, dict(consumer_snps_used=int(ok.sum()))


def main(name: str) -> None:
    module = C.MODULES[name]
    groups, singles = targets_of(module)
    OUT.mkdir(parents=True, exist_ok=True)
    ind = individuals(module)
    print(f"panel: {module.get('panel', C.DEFAULT_PANEL)}", flush=True)

    panel = C.PANELS[module.get("panel", C.DEFAULT_PANEL)]
    snp = pd.read_csv(part(panel["prefix"], ".snp"), sep=r"\s+", header=None,
                      names=["id", "chr", "cm", "bp", "a1", "a2"], dtype={"id": str, "chr": str, "a1": str, "a2": str})
    auto = snp.chr.isin([str(i) for i in range(1, 23)]).values
    G = read_panel(panel["prefix"], ind.row.to_numpy(dtype=np.int64))[:, auto]   # n x m, 3 = missing
    G[G == 3] = 9
    info = {}
    if module.get("consumer"):
        col, info = consumer_column(snp[auto].reset_index(drop=True))
        G = np.vstack([G, col[None, :]])
        ind = pd.concat([ind, pd.DataFrame(dict(gid=["Me"], row=[-1], pop=["Me"]))], ignore_index=True)
        if module.get("mask_copies"):   # each single target again, masked to the user's SNPs
            miss = col == 9
            for gid in singles.values():
                g = G[ind.index[ind.gid == gid][0]].copy()
                g[miss] = 9
                G = np.vstack([G, g[None, :]])
                ind = pd.concat([ind, pd.DataFrame(dict(gid=[f"{gid}_meSNPs"], row=[-1], pop=[f"{gid}_meSNPs"]))], ignore_index=True)
        print(f"Me: {info["consumer_snps_used"]:,} autosomal SNPs called on this panel", flush=True)

    counts = ind["pop"].value_counts()
    masked = [f"{g}_meSNPs" for g in singles.values()] if module.get("mask_copies") else []
    target_pops = groups + list(singles.values()) + masked + (["Me"] if module.get("consumer") else [])
    # Sources and outgroups must be present; a target group the panel does not carry is dropped with a notice
    # (the Human Origins array genotypes present-day samples that the 1240K capture does not).
    needed = list(C.OUTGROUPS) + module["right"] + module["pool"]
    missing = [p for p in needed if p not in counts]
    if missing:
        raise ValueError(f"no individuals for sources/outgroups: {missing}")
    absent = [p for p in target_pops if p not in counts]
    if absent:
        print(f"not in this panel, dropped: {', '.join(absent)}", flush=True)
        target_pops = [p for p in target_pops if p in counts]
    if not target_pops:
        raise ValueError("no target populations remain in this panel")

    lines = (G.T + ord("0")).astype(np.uint8)
    with open(OUT / f"{name}.geno", "wb") as fh:
        for row in lines:
            fh.write(row.tobytes() + b"\n")
    snp[auto].to_csv(OUT / f"{name}.snp", sep="\t", header=False, index=False)
    ind.assign(sex="U")[["gid", "sex", "pop"]].to_csv(OUT / f"{name}.ind", sep="\t", header=False, index=False)

    labels = {g: g for g in groups} | {v: k for k, v in singles.items()} | {f"{v}_meSNPs": f"{k} (user's SNPs)" for k, v in singles.items() if masked} | ({"Me": "(Personal) Me!"} if module.get("consumer") else {})
    spec = dict(module=name, prefix=str(OUT / name), outgroups=list(C.OUTGROUPS), right=module["right"],
                pool=module["pool"], paper_model=module.get("paper_model"), max_sources=module["max_sources"],
                targets=target_pops, labels=labels, per_target=bool(singles or module.get("consumer")),
                panel=module.get("panel", C.DEFAULT_PANEL), p_accept=C.P_ACCEPT, n=counts.to_dict(),
                leave_one_out_right=bool(module.get("leave_one_out_right")), **info)
    (OUT / f"{name}.json").write_text(json.dumps(spec, indent=1, ensure_ascii=False))
    print(f"wrote {len(ind)} individuals x {int(auto.sum())} SNPs to {OUT}/{name}.*", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "neolithic")
