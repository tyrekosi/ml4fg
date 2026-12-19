"""Step 1 of the qpAdm study: export one module's individuals from AADR to EIGENSTRAT, plus a spec for qpadm.R.

    python studies/qpadm/extract.py neolithic

Who goes in:
  outgroups and references  AADR group labels from config.py (FAIL/CRITICAL individuals dropped)
  the report's four sources the individuals the NNLS used (data/processed/samples.parquet, groups in
                            gpbayes.config.ANCESTRY_SOURCES), so qpAdm and NNLS share their reference people
  targets                   the radiocarbon-dated genomes of each target group, i.e. exactly the individuals
                            whose NNLS proportions compare.py averages

Writes data/qpadm/<module>.{geno,snp,ind} (autosomes, 9 = missing) and data/qpadm/<module>.json.
Needs the raw AADR files in data/aadr/ (see data/README.md).
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import config as C  # noqa: E402

from gpbayes.genotypes import GENO, SNP, read_tgeno  # noqa: E402
from gpbayes.paths import DATA_DIR, SAMPLES_PATH  # noqa: E402

OUT = DATA_DIR / "qpadm"


def individuals(module: dict) -> pd.DataFrame:
    """One row per individual: gid, AADR row, population label."""
    anno = pd.read_csv(GENO.with_suffix(".anno"), sep="\t", dtype=str, usecols=[0, 14, 47])
    anno.columns = ["gid", "group", "assess"]
    anno["row"] = np.arange(len(anno))
    anno = anno[~anno.assess.str.contains("FAIL|CRITICAL", na=False)]
    fixed = {**C.OUTGROUPS, **{k: v for k, v in C.REFERENCES.items() if k in module["right"]}}
    g2p = {g: p for p, gs in fixed.items() for g in gs}
    parts = [anno[anno.group.isin(g2p)].assign(pop=lambda x: x.group.map(g2p))[["gid", "row", "pop"]]]

    s = pd.read_parquet(SAMPLES_PATH)
    for name in module["pool"]:   # the report's sources: the NNLS reference individuals
        sel = s[s.group.isin(C.PAPER_SOURCES[name])]
        parts.append(pd.DataFrame(dict(gid=sel.gid, row=sel.row, pop=name)))
    tg = s[(s.set == "direct") & s.group.isin(module["targets"])]
    parts.append(pd.DataFrame(dict(gid=tg.gid, row=tg.row, pop=tg.group)))

    ind = pd.concat(parts, ignore_index=True)
    dup = ind.gid.duplicated(keep=False)
    if dup.any():
        raise ValueError(f"individuals in more than one population: {sorted(ind.gid[dup].unique())[:10]}")
    return ind


def main(name: str) -> None:
    module = C.MODULES[name]
    OUT.mkdir(parents=True, exist_ok=True)
    ind = individuals(module)
    counts = ind["pop"].value_counts()
    missing = [p for p in list(C.OUTGROUPS) + module["right"] + module["pool"] + module["targets"] if p not in counts]
    if missing:
        raise ValueError(f"no individuals for: {missing}")
    print(counts.to_string(), flush=True)

    snp = pd.read_csv(SNP, sep=r"\s+", header=None, names=["id", "chr", "cm", "bp", "a1", "a2"])
    auto = snp.chr.astype(str).isin([str(i) for i in range(1, 23)]).values
    G = read_tgeno(ind.row.values)[:, auto]           # n x m, 3 = missing
    G[G == 3] = 9
    lines = (G.T.astype(np.uint8) + ord("0")).view("S1").reshape(G.shape[1], G.shape[0])
    with open(OUT / f"{name}.geno", "wb") as fh:
        for row in lines:
            fh.write(row.tobytes() + b"\n")
    snp[auto].to_csv(OUT / f"{name}.snp", sep="\t", header=False, index=False)
    ind.assign(sex="U")[["gid", "sex", "pop"]].to_csv(OUT / f"{name}.ind", sep="\t", header=False, index=False)

    spec = dict(module=name, prefix=str(OUT / name), outgroups=list(C.OUTGROUPS), right=module["right"],
                pool=module["pool"], paper_model=module["paper_model"], targets=module["targets"],
                p_accept=C.P_ACCEPT, n=counts.to_dict())
    (OUT / f"{name}.json").write_text(json.dumps(spec, indent=1))
    print(f"wrote {len(ind)} individuals x {int(auto.sum())} SNPs to {OUT}/{name}.*", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "neolithic")
