# 1240K Panel Study (analysis only)

What changes if the ancestry coordinates are rebuilt on AADR's 1240K panel instead of the Human Origins
compatibility set the report uses. **Nothing here feeds the report, the explorer, or `data/processed/`.**

```sh
python studies/panel_1240k/rebuild_pcs.py      # -> features_1240k.parquet, basis_1240k.csv   (~20 s)
python studies/panel_1240k/crossval_1240k.py   # -> crossval_compare.csv                      (~100 s)
```

Needs `data/aadr/v66.p1_1240K.{geno,snp,ind,anno}`.

## The constraint that shapes everything

The 1240K panel has the **same ancient individuals** as the HO set (15 more; the same 9,148 directly dated) at
4.2x the positions. But only **249 of the report's 2,014 present-day basis genomes** are in it, because those
were typed on the Human Origins *array*, which measures HO positions and nothing else. The basis cannot be
carried over, and no further download fixes that.

So this study builds a different basis from what 1240K does have: **683 shotgun-sequenced present-day West
Eurasians across 51 populations** (vs 2,014 across far more), then re-derives PCs and the four-source NNLS on
the same 4,238 dated genomes, using the report's own source individuals.

## Findings

**Ancestry proportions are panel-independent.** Correlation between the two panels' NNLS output, over the same
genomes and the same sources: WHG 0.997, Anatolia N 0.998, Steppe 0.997, Iran N 0.983, with means matching to
0.002. That is a useful robustness result for the report's ancestry feature.

**The PCs are not.** |r| with the report's PCs: PC1 0.857, PC2 0.567, PC3 0.445, PC4 0.075, PC5 0.067. The
reason is in the eigenvalues: 25.4%, 12.4%, 10.2%, 9.5%, 7.5%, then 7.1 / 7.0 / 7.0 / 7.0 / 6.9 — flat after
PC3. With 683 individuals dominated by TSI and GBR, PC4 and PC5 are noise. The report's basis has the
population coverage to define them.

**So dating gets worse, despite 4.4x the SNPs per genome** (median 108,082 -> 479,590). The report's own
site-grouped 5-fold CV, identical folds and procedure, differing only in the coordinates:

| Basis | MAE | MedAE | within 500 y | over 1000 y | 90% coverage | mean width | CRPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| report (HO, 2,014 moderns) | **858** | 502 | 49.9% | 29.8% | 76.3% | 2,783 | **636** |
| 1240K (683 moderns) | 968 | 645 | 43.2% | 35.7% | 82.0% | 3,641 | 699 |

Coverage rises only because the intervals are 31% wider. Point estimates are 13% worse.

*(The HO arm here gives MAE 858 against the report's published 826, because the kernel is fit once on the whole
set rather than as the pipeline does it. Both arms are treated identically, so the comparison stands.)*

**Conclusion: keep the HO basis for GP-Bayes.** A PCA basis is limited by how well its reference panel spans
the variation, not by how many SNPs it has. The 1240K panel's value is in f-statistics, where no basis is
involved and the SNP gain is real — see `studies/qpadm` (`levant_1240k`).
