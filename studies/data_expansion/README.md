# Data Expansion Study (analysis only)

How much more training data each expansion option would give GP-Bayes, and where it would land, measured on the
AADR annotation files alone (no genotypes needed). Nothing here changes the report's dataset.

```sh
python studies/data_expansion/scenarios.py   # -> results/studies/data_expansion/scenarios.csv, new_by_region_period.csv
python studies/data_expansion/gaps.py        # -> results/studies/data_expansion/gaps.csv, results/figs/data_gaps.png
```

## Findings

Radiocarbon-dated training genomes, rerunning the report's filter cascade with one change at a time (the
baseline here is 4,275, vs 4,238 in the report, as the report's run also checked the genotype file):

| Option | Dated genomes | Added |
| --- | ---: | ---: |
| Report: HO panel, ≥ 20k SNPs, West Eurasia, no 1st-degree relatives | 4,275 | — |
| HO panel, ≥ 10k SNPs | 4,535 | +261 |
| HO panel, ≥ 5k SNPs | 4,685 | +412 |
| 1240K genotypes, ≥ 20k 1240K SNPs | 4,691 | +424 |
| Keep 1st-degree relatives | 4,432 | +157 |
| Whole world (needs a global PCA basis and field grid) | 6,124 | +1,851 |
| All of the above together | 7,059 | +2,792 |

- **Inside West Eurasia, the 1240K panel adds ~10%, about what lowering the HO threshold to 5k SNPs adds.** The
  1240K release has no extra people here: it counts more SNPs for the same low-coverage genomes, so some pass
  the threshold. Its real gain is sharper PCs for the genomes we already have, but the PCA basis would need
  present-day genomes typed on 1240K (the HO moderns are not).
- **The big jump is geographic**: going global adds ~1,850 dated genomes, mostly East and South Asia, the
  Americas and Africa. That needs a world PCA basis (or several regional ones) and a larger field grid.
- **Gaps** (`data_gaps.png`): the field is least certain in North Africa and southern Iberia at every period, on
  the steppe and in the Caucasus/Iran before 8,000 BP, and in northern Europe before 7,000 BP. A lower SNP
  threshold barely touches these: they are short of genomes in AADR, not short of coverage. Filling them needs
  new publications, or the context-dated genomes (studies/context_dates).

## Getting the 1240K genotypes

Not downloaded. The v66.p1 1240K `.geno/.snp/.ind` files (several GB) are on the Reich Lab Dataverse
(https://dataverse.harvard.edu/dataverse/reich_lab), next to the HO release this repository uses. The
`.anno` is already in `data/aadr/`. Check the Dataverse for a release newer than v66 first.
