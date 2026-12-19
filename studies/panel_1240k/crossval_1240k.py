"""Does the 1240K-based PCA basis date better or worse than the report's? Analysis only.

    python studies/panel_1240k/crossval_1240k.py        (after rebuild_pcs.py)

Runs the report's own site-grouped 5-fold cross-validation twice on the same 4,238 genomes, the same folds and
the same kernel search: once on the report's PCs (Human Origins basis, 2,014 present-day West Eurasians) and
once on the 1240K PCs (683 shotgun present-day West Eurasians, 4.4x the SNPs per genome). Everything except the
ancestry coordinates is held fixed, so the difference is the basis.

Writes results/studies/panel_1240k/crossval_compare.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from gpbayes import GPBayes, learn_kernel, metrics, summarize  # noqa: E402
from gpbayes.config import GP_FEATS  # noqa: E402
from gpbayes.data import load_dataset  # noqa: E402
from gpbayes.paths import RESULTS_DIR  # noqa: E402
from gpbayes.splits import attach_folds, site_splits  # noqa: E402

OUT = RESULTS_DIR / "studies" / "panel_1240k"


def cv(d: pd.DataFrame, tag: str) -> dict:
    kernel = learn_kernel(d)
    pred, lo, hi, crps = (np.zeros(len(d)) for _ in range(4))
    for tr, te in site_splits(d):
        gp = GPBayes(kernel).fit(tr)
        s = summarize(gp.posterior(te, "spatial"), te.date.values)
        idx = te.index.to_numpy()
        pred[idx], lo[idx], hi[idx], crps[idx] = s["pred"], s["lo"], s["hi"], s["crps"]
        print(f"  {tag}: fold done ({len(te)} held out)", flush=True)
    m = metrics(d.date.values, pred, extra=dict(lo=lo, hi=hi, crps=crps))
    return dict(basis=tag, **{k: round(float(v), 1) for k, v in m.items()})


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    base = attach_folds(load_dataset().query("set == 'direct'").reset_index(drop=True))
    new = pd.read_parquet(OUT / "features_1240k.parquet").set_index("gid")

    rows = [cv(base, "report (HO basis)")]
    alt = base.copy()
    for f in GP_FEATS:
        alt[f] = new.loc[alt.gid, f].to_numpy()
    rows.append(cv(alt, "1240K basis"))

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "crossval_compare.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n" + out.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
