"""Reading AADR genotypes in packed TGENO format (2 bits per SNP, 3 = missing)."""
from __future__ import annotations

import numpy as np

from .paths import GENO_PATH, SNP_PATH

GENO = GENO_PATH
SNP = SNP_PATH


def read_tgeno(rows):
    with open(GENO_PATH, "rb") as f:
        hdr = f.read(48).split(b"\0")[0].split()
    assert hdr[0] == b"TGENO"
    nind, nsnp = int(hdr[1]), int(hdr[2])
    rowlen = max(48, -(-nsnp // 4))
    mm = np.memmap(GENO_PATH, dtype=np.uint8, mode="r", offset=48, shape=(nind, rowlen))
    packed = np.asarray(mm[np.sort(rows)])[np.argsort(np.argsort(rows))]
    g = np.empty((len(rows), rowlen * 4), dtype=np.int8)
    for k, shift in enumerate((6, 4, 2, 0)):
        g[:, k::4] = (packed >> shift) & 3
    return g[:, :nsnp]
