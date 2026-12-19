"""Admixture data for the static explorer: the report's NNLS split per genome, and accepted qpAdm models.

Called by interface/build.py; writes docs/data/admixture.json:
  nnls     {gid: [WHG, AnatoliaN, Steppe, IranN]} for every dated genome (the report's feature, 2 d.p.)
  fits     {key: [{pool, model, w, se, p}]}, key = a genome ID (single-genome modules) or "group:<AADR group>"
           (group modules); accepted models only, most parsimonious first, at most MAX_PER_POOL per pool
  fail     {key: {pool: best p}} where a pool was tried but no model passed
Reads results/studies/qpadm/*_models.csv (studies/qpadm). Missing files are skipped, so the explorer builds
without the qpAdm study.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from gpbayes.config import ANCESTRY_SOURCES
from gpbayes.paths import FEATURES_PATH, RESULTS_DIR

QPADM_DIR = RESULTS_DIR / "studies" / "qpadm"
POOL_OF = {   # module -> how the page labels its pool
    "neolithic": "report's 4 sources", "neolithic_distal": "distal", "bronze_iron": "proximal",
    "featured_distal": "distal", "featured_proximal": "proximal",
    "levant": "Levant, with Natufians", "levant_proximal": "Levant, Bronze Age sources",
}
MAX_PER_POOL = 3


def _fits(gids_by_group: dict[str, set], extra_ids: set) -> tuple[dict, dict]:
    fits, fail = {}, {}
    for module, pool in POOL_OF.items():
        f = QPADM_DIR / f"{module}_models.csv"
        if not f.exists():
            continue
        m = pd.read_csv(f)
        wcols = [c for c in m.columns if c.startswith("w_")]
        for target, g in m.groupby("target"):
            key = target if (target in extra_ids or "." in target or target == "Me") else f"group:{target}"
            if key.startswith("group:") and target not in gids_by_group:
                continue
            acc = g[g.accepted].sort_values(["n_sources", "p"], ascending=[True, False]).head(MAX_PER_POOL)
            if acc.empty:
                fail.setdefault(key, {})[pool] = round(float(g.p.max()), 4)
                continue
            for r in acc.itertuples(index=False):
                src = [c[2:] for c in wcols if getattr(r, c) != 0]
                fits.setdefault(key, []).append(dict(
                    pool=pool, model=src, p=round(float(r.p), 3),
                    w=[round(float(getattr(r, f"w_{s}")), 3) for s in src],
                    se=[round(float(getattr(r, f"se_{s}")), 3) for s in src]))
    return fits, fail


def build(dr: pd.DataFrame, out_dir: Path, extra_ids: set) -> int:
    q = [f"q_{s}" for s in ANCESTRY_SOURCES]
    f = pd.read_parquet(FEATURES_PATH)[["gid"] + q].set_index("gid")
    f = f.reindex(dr.gid).dropna()
    nnls = {g: [round(float(v), 2) for v in row] for g, row in zip(f.index, np.asarray(f))}
    fits, fail = _fits(dr.groupby("group").gid.apply(set).to_dict(), extra_ids)
    data = dict(nnls_sources=list(ANCESTRY_SOURCES), nnls=nnls, fits=fits, fail=fail)
    (out_dir / "admixture.json").write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False))
    return len(fits)
