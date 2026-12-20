"""Why does adding contextual genomes hurt: the field, or the prior? Analysis only.

    python studies/data_expansion/prior_source.py

GPBayes.posterior("spatial") multiplies the field's likelihood by spatial_log_prior, which is a kernel density
over *the training set's dates* near the target. So training on the 4,418 contextually dated genomes changes
two things at once: the ancestry field, and the prior over dates. Those genomes are not spread evenly in time
-- relative to the radiocarbon set they are +415% in 0-1k BP and +222% in 1-2k BP -- so the prior shifts
towards recent dates whatever the field does.

This runs the 2x2 to separate them: the field is fit on one set, and the coordinates used for the prior are
swapped independently afterwards (GPBayes.prior reads self.tr, so it can be set to a different subset than
the one the GP was fit on).

Scored on the same held-out radiocarbon genomes as every other arm.
Writes results/studies/data_expansion/prior_source.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "studies" / "data_expansion"))
from expand_cv import build  # noqa: E402

from gpbayes import GPBayes, learn_kernel, metrics, summarize  # noqa: E402
from gpbayes.config import N_FOLDS  # noqa: E402
from gpbayes.paths import RESULTS_DIR  # noqa: E402

OUT = RESULTS_DIR / "studies" / "data_expansion"
COORDS = ["lat", "lon", "date"]


def arm(d: pd.DataFrame, field: tuple[str, ...], prior: tuple[str, ...], tag: str) -> dict:
    test = d[d.origin == "c14"].reset_index(drop=True)
    kernel = learn_kernel(test)
    fpool, ppool = d[d.origin.isin(field)], d[d.origin.isin(prior)]
    pred, lo, hi, crps = (np.zeros(len(test)) for _ in range(4))
    for k in range(N_FOLDS):
        ftr = fpool[[m[k] for m in fpool.trainable]]
        ptr = ppool[[m[k] for m in ppool.trainable]]
        te = test[test.fold == k]
        gp = GPBayes(kernel).fit(ftr)
        gp.tr = ptr[COORDS].values          # the prior reads self.tr; the field is already fit
        s = summarize(gp.posterior(te, "spatial"), te.date.values)
        i = te.index.to_numpy()
        pred[i], lo[i], hi[i], crps[i] = s["pred"], s["lo"], s["hi"], s["crps"]
    m = metrics(test.date.values, pred, extra=dict(lo=lo, hi=hi, crps=crps))
    print(f"  {tag:44s} MAE {m['MAE']:7.1f}   cov90 {m['cov90']:5.1f}", flush=True)
    return dict(arm=tag, **{k: round(float(v), 1) for k, v in m.items()})


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d = build()
    C, X = ("c14",), ("c14", "ctx")
    rows = [
        arm(d, C, C, "field radiocarbon | prior radiocarbon (report)"),
        arm(d, X, X, "field + contextual | prior + contextual"),
        arm(d, X, C, "field + contextual | prior radiocarbon"),
        arm(d, C, X, "field radiocarbon | prior + contextual"),
    ]
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "prior_source.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n" + out.to_string(index=False))


if __name__ == "__main__":
    main()
