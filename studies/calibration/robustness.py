"""Does the calibration fix hold on the harder split? Analysis only.

    python studies/calibration/robustness.py

The site split holds out places; the publication split holds out whole studies, so it also absorbs
batch effects between labs, and every method does worse on it. This checks that the rescaled Student-t
likelihood is an improvement there too, and not something tuned to the site split.

Writes results/studies/calibration/robustness.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "studies" / "calibration"))
from correlated_pcs import build_arrays  # noqa: E402
from heavy_tails import ll_base, ll_t, nu_fit, scale_fit, with_temp  # noqa: E402

from gpbayes.evaluate import no_fit, run_variants  # noqa: E402
from gpbayes.paths import RESULTS_DIR  # noqa: E402

OUT = RESULTS_DIR / "studies" / "calibration"


def fit(Ao):
    c = scale_fit(Ao)["c"]
    return {"c": c, "nu": nu_fit(Ao, c)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for split in ("site", "study"):
        A = build_arrays(split)
        V = {
            "base (report)": (no_fit, ll_base),
            "base+temp": (with_temp(no_fit, ll_base, "spatial"), ll_base),
            "rescaled + student-t": (fit, ll_t),
            "rescaled + student-t + temp": (with_temp(fit, ll_t, "spatial"), ll_t),
        }
        t, _, _ = run_variants(A, V, split, priors=("spatial",))
        rows.append(t)
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(OUT / "robustness.csv", index=False)
    pd.set_option("display.width", 230)
    print(out.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
