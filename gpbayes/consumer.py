"""Read a local consumer DNA export (23andMe / AncestryDNA / MyHeritage) onto the PCA basis."""
from __future__ import annotations

import gzip
import io
import re
import zipfile

import numpy as np
import pandas as pd

from .project import load_basis, project

AMBIGUOUS = {frozenset("AT"), frozenset("CG")}
_RS = re.compile(r"^rs\d+$")


def _open_text(path):
    path = str(path)
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if not n.startswith("__") and n.endswith((".txt", ".csv", ".tsv")))
            return io.StringIO(z.read(name).decode("utf-8", "replace"))
    if path.endswith(".gz"):
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")


def read_consumer(path):
    with _open_text(path) as fh:
        rows = []
        for line in fh:
            if not line or line[0] in "#\r\n":
                continue
            f = line.rstrip("\n").replace('"', "").split("\t")
            if len(f) < 4:
                f = line.rstrip("\n").replace('"', "").split(",")
            if len(f) < 4 or not _RS.match(f[0]):
                continue
            if len(f) >= 5 and len(f[3]) == 1 and len(f[4]) == 1:
                a, b = f[3].upper(), f[4].upper()
            else:
                gt = f[3].upper()
                if len(gt) == 1:
                    a = b = gt
                elif len(gt) == 2:
                    a, b = gt[0], gt[1]
                else:
                    continue
            if a in "ACGT" and b in "ACGT":
                rows.append((f[0], a, b))
    if not rows:
        raise ValueError(f"no usable genotype rows found in {path}")
    return pd.DataFrame(rows, columns=["rsid", "g1", "g2"]).drop_duplicates("rsid")


def to_basis_dosage(df, B=None):
    B = B or load_basis()
    idx = pd.Series(np.arange(len(B["snp_id"])), index=B["snp_id"])
    j = df.rsid.map(idx)
    hit = j.notna()
    j = j[hit].astype(int).values
    g1, g2 = df.g1.values[hit.values], df.g2.values[hit.values]
    a1, a2 = B["a1"][j], B["a2"][j]
    amb = np.array([frozenset((x, y)) in AMBIGUOUS for x, y in zip(a1, a2)])
    ok = ((g1 == a1) | (g1 == a2)) & ((g2 == a1) | (g2 == a2))
    use = ok & ~amb
    dose = np.full(len(B["snp_id"]), np.nan)
    dose[j[use]] = (g1[use] == a1[use]).astype(float) + (g2[use] == a1[use]).astype(float)
    return dose, dict(
        file_snps=len(df),
        in_basis=int(hit.sum()),
        strand_ambiguous=int(amb.sum()),
        allele_mismatch=int((~ok).sum()),
        used=int(use.sum()),
        basis_snps=len(B["snp_id"]),
    )


def project_consumer(path, B=None, method="lsq", ref_sd=None):
    B = B or load_basis()
    dose, rep = to_basis_dosage(read_consumer(path), B)
    pcs, nobs = project(dose[None, :], B, method=method, ref_sd=ref_sd)
    rep["projected_snps"] = int(nobs[0])
    rep["projection"] = method
    return pcs[0], rep
