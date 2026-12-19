"""Step 08: ADMIXTOOLS-style D-statistics and per-individual f4-ratio steppe ancestry (compute only).

Outputs:
  results/dstats.csv
  results/f4ratio_steppe.csv
  results/f4ratio_summary.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from gpbayes.data import load_dataset
from gpbayes.genotypes import read_tgeno
from gpbayes.paths import ANNO_PATH, RESULTS_DIR, SNP_PATH

POPS = {
    "Mbuti": ["Mbuti"],
    "Yamnaya": ["Russia_Samara_EBA_Yamnaya", "Russia_Kalmykia_EBA_Yamnaya"],
    "AnatoliaN": ["Turkey_N"],
    "WHG": ["Luxembourg_Loschbour_Mesolithic", "France_Mesolithic", "Spain_Mesolithic"],
    "LBK": [
        "Austria_N_LBK", "Slovakia_N_LBK",
        "Germany_DerenburgMeerenstieg2_N_LBK", "Germany_HalberstadtSonntagsfeld_EN_LBK",
    ],
    "CordedWare": ["Czechia_EBA_CordedWare", "Germany_Esperstedt_CordedWare", "Poland_CordedWare"],
    "England_N": ["England_N"],
    "England_BellBeaker": ["England_BellBeaker"],
    "Sardinian": ["Sardinian"],
    "French": ["French"],
}


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    anno = pd.read_csv(ANNO_PATH, sep="\t", dtype=str, usecols=[0, 14, 47])
    anno.columns = ["gid", "group", "assess"]
    anno["row"] = np.arange(len(anno))
    snp = pd.read_csv(SNP_PATH, sep=r"\s+", header=None, names=["id", "chr", "cm", "bp", "a1", "a2"])
    auto = snp.chr.astype(str).isin([str(i) for i in range(1, 23)]).values
    block = (snp.chr.astype(str) + "_" + (snp.bp // 5_000_000).astype(str)).values[auto]

    pass_ = anno.assess.str.strip().isin(["Pass", "PROVISIONAL_PASS", "MERGE_PASS"])
    pop_rows = {k: anno.row[anno.group.isin(v) & pass_].values for k, v in POPS.items()}

    d = load_dataset()
    test = d[(d.set == "direct") & d.region.isin(["W & Central Europe", "Britain & Ireland"])].reset_index(drop=True)
    gid2row = dict(zip(anno.gid, anno.row))
    test_rows = test.gid.map(gid2row).values

    allrows = np.unique(np.concatenate(list(pop_rows.values()) + [test_rows]))
    G = read_tgeno(allrows)[:, auto].astype(np.float32)
    G[G == 3] = np.nan
    F = G / 2.0
    pos = {r: i for i, r in enumerate(allrows)}
    freq = {k: np.nanmean(F[[pos[r] for r in v]], 0) for k, v in pop_rows.items()}
    ub, binv = np.unique(block, return_inverse=True)

    def jackknife(num, den):
        ok = ~(np.isnan(num) | np.isnan(den))
        bn = np.bincount(binv[ok], num[ok], len(ub))
        bd = np.bincount(binv[ok], den[ok], len(ub))
        m = np.bincount(binv[ok], minlength=len(ub)).astype(float)
        keep = m > 0
        bn, bd, m = bn[keep], bd[keep], m[keep]
        est = bn.sum() / bd.sum()
        loo = (bn.sum() - bn) / (bd.sum() - bd)
        h = m.sum() / m
        g = len(m)
        jk = g * est - np.sum((1.0 - m / m.sum()) * loo)
        var = np.sum(((h * est - (h - 1.0) * loo - jk) ** 2) / (h - 1.0)) / g
        return float(est), float(np.sqrt(var))

    def Dstat(a, b, c, dd):
        pa, pb, pc, pd_ = (freq[x] if isinstance(x, str) else x for x in (a, b, c, dd))
        num = (pa - pb) * (pc - pd_)
        den = (pa + pb - 2 * pa * pb) * (pc + pd_ - 2 * pc * pd_)
        return jackknife(num, den)

    def f4(a, b, c, dd):
        pa, pb, pc, pd_ = (freq[x] if isinstance(x, str) else x for x in (a, b, c, dd))
        return jackknife((pa - pb) * (pc - pd_), np.where(np.isnan(pa + pb + pc + pd_), np.nan, 1.0))

    tests = [
        ("Mbuti", "Yamnaya", "LBK", "CordedWare", "Corded Ware has more steppe ancestry than LBK farmers"),
        ("Mbuti", "Yamnaya", "England_N", "England_BellBeaker", "British Beakers have more steppe than British Neolithic"),
        ("Mbuti", "WHG", "AnatoliaN", "LBK", "LBK farmers have some WHG admixture beyond Anatolian farmers"),
        ("Mbuti", "AnatoliaN", "French", "Sardinian", "Sardinians retain more Anatolian-farmer ancestry than French"),
        ("Mbuti", "Yamnaya", "Sardinian", "French", "French have more steppe ancestry than Sardinians"),
        ("Mbuti", "Yamnaya", "LBK", "AnatoliaN", "LBK slightly closer to Yamnaya than Anatolia_N"),
    ]
    rows = []
    for a, b, c, dd, why in tests:
        D, se = Dstat(a, b, c, dd)
        rows.append(dict(test=f"D({a}, {b}; {c}, {dd})", D=D, SE=se, Z=D / se, expectation=why))
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "dstats.csv", index=False)

    denom, _ = f4("Mbuti", "Yamnaya", "AnatoliaN", "Yamnaya")
    alpha, alpha_se = [], []
    for r in test_rows:
        v, se = f4("Mbuti", "Yamnaya", "AnatoliaN", F[pos[r]])
        alpha.append(v / denom)
        alpha_se.append(se / abs(denom))
    test["alpha_steppe_f4"] = alpha
    test["alpha_se"] = alpha_se
    test[["gid", "group", "date", "region", "q_Steppe", "alpha_steppe_f4", "alpha_se"]].to_csv(
        RESULTS_DIR / "f4ratio_steppe.csv", index=False
    )

    rho = float(spearmanr(test.alpha_steppe_f4, test.q_Steppe).statistic)
    neo = test[test.date.between(5000, 7500)]
    summary = pd.DataFrame([
        ("rho_f4_vs_nnls", rho),
        ("neolithic_nnls_steppe_pct", 100.0 * float(neo.q_Steppe.median())),
        ("neolithic_f4_steppe_pct", 100.0 * float(neo.alpha_steppe_f4.median())),
        ("n_tested", len(test)),
    ], columns=["key", "value"])
    summary.to_csv(RESULTS_DIR / "f4ratio_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
