"""Test whether posterior peak count tracks admixture once date and region are controlled.

Outputs:
  results/studies/flow_signal_summary.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from gpbayes.config import QS
from gpbayes.data import load_dataset
from gpbayes.paths import STUDIES_RESULTS_DIR


def _resid(y, X):
    X = np.column_stack([np.ones(len(X)), X])
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]


def main() -> None:
    d = load_dataset()
    d = d[d.set == "direct"][["gid", "date", "region"] + QS].copy()
    q = d[QS].values.clip(1e-9, 1.0)
    q = q / q.sum(1, keepdims=True)
    d["H"] = -(q * np.log(q)).sum(1)

    m = pd.read_parquet(STUDIES_RESULTS_DIR / "multimodality_per_sample.parquet")
    m = m[m.split == "site/flat"].merge(d, on="gid")

    rho_raw, p_raw = spearmanr(m["H"], m["n_peaks"])
    reg = pd.get_dummies(m.region, drop_first=True).values.astype(float)
    t = m.date.values / 1000.0
    X = np.column_stack([t, t ** 2, reg])
    rho_ctrl, p_ctrl = spearmanr(_resid(m.H.values, X), _resid(m.n_peaks.values.astype(float), X))
    print(f"raw spearman(entropy, n_peaks)        = {rho_raw:+.3f} (p = {p_raw:.2g})")
    print(f"controlled partial spearman           = {rho_ctrl:+.3f} (p = {p_ctrl:.2g})")

    rows = []
    for lab, sub in (
        ("single-peak", m[m.n_peaks == 1]),
        ("2 peaks", m[m.n_peaks == 2]),
        ("3+ peaks", m[m.n_peaks >= 3]),
    ):
        rows.append(dict(
            group=lab,
            n=len(sub),
            mae_median=float(sub.err_median.mean()),
            mae_best_peak=float(sub.err_best_peak.mean()),
            partial_rho_entropy_peaks=float(rho_ctrl),
            partial_p_entropy_peaks=float(p_ctrl),
        ))
    out = pd.DataFrame(rows)
    out.to_csv(STUDIES_RESULTS_DIR / "flow_signal_summary.csv", index=False)
    print("\n", out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
