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

## The 1240K and 2M panels (downloaded, v66.p1)

Both are now in `data/aadr/`, checksum-verified against the release's `md5sum` file. What they actually change:

| Panel | Individuals | Autosomal SNPs | Ancient | Present-day |
| --- | ---: | ---: | ---: | ---: |
| HO compatibility (the report's) | 27,594 | 276,725 | 19,120 | 8,474 |
| 1240K | 23,089 | 1,150,639 | 19,134 | 3,970 |
| 2M | 23,104 | 1,878,396 | 19,134 | 3,970 |

- **Not more samples: more positions.** The bigger panels carry the same ancient people (15 more, and the same
  9,148 directly dated), at 4.2x and 6.8x the positions. HO positions are a subset of 1240K, so anything can be
  re-run on either and compared.
- **The PCA basis cannot move.** Only 249 of the report's 2,014 present-day West Eurasians are in 1240K: those
  genomes were typed on the Human Origins *array*, which measures HO positions and nothing else, so no download
  fixes this. The 1240K panel does hold 683 shotgun-sequenced present-day West Eurasians across 51 populations,
  which is a different basis, not the same one at higher resolution (see studies/panel_1240k).
- **2M adds little over 1240K** where it matters here: for a consumer genome it raises usable SNPs from 317,866
  to 355,855 (+12%), despite 63% more positions, because the extra sites are not on consumer arrays.
- **Where the gain is real: f-statistics.** qpAdm on 1240K gets 4.2x the SNPs with no basis involved; for a
  consumer genome that is 317,866 usable SNPs instead of 50,475 (see studies/qpadm, `levant_1240k`).

## Does more data actually help? (expansion study)

```sh
python studies/data_expansion/extend_box.py 90   # project genomes east of 60E onto the report's basis
python studies/data_expansion/expand_cv.py       # seven arms, site-grouped CV            (~15 min)
python studies/data_expansion/prior_source.py    # is it the field or the prior?          (~7 min)
python studies/data_expansion/best_config.py     # paired significance test               (~7 min)
```

Two expansions need no new downloads: the **4,418 contextually dated genomes** already sitting in
`data/processed/features.parquet` unused, and **1,526 genomes east of the report's 60 E bound** (827
radiocarbon), projected onto the report's own basis with the same lsqproject. Together they would more than
double the 4,238 the model trains on. Every arm below is scored on the **same held-out radiocarbon genomes**.

| arm | train | MAE | MedAE | within 500 y | cov90 |
| --- | ---: | ---: | ---: | ---: | ---: |
| report: radiocarbon, 60 E box | 3,395 | **858.5** | 502 | 49.9% | 76.3 |
| + radiocarbon east to 90 E | 4,131 | 865.8 | 523 | 48.7% | 78.0 |
| + everything east to 90 E | 4,774 | 872.2 | 526 | 48.3% | 79.1 |
| + contextual (stated sigma) | 7,355 | 881.2 | 519 | 48.7% | 76.6 |
| + contextual, sigma x5 | 7,355 | 881.8 | 530 | 48.1% | 75.7 |
| + contextual, sigma x20 | 7,355 | 875.2 | 527 | 48.1% | 75.5 |
| + everything | 8,771 | 881.4 | 534 | 48.0% | 78.7 |

**Every expansion makes dating worse.** Downweighting contextual dates converges back towards the baseline
rather than beating it, which is what it looks like when data carries no usable signal rather than merely
noisy signal.

### Why: the prior, not the field

`GPBayes.posterior("spatial")` multiplies the field's likelihood by `spatial_log_prior`, a kernel density over
**the training set's dates** near the target. The contextual genomes are not spread evenly in time -- against
the radiocarbon set they are +415% in 0-1k BP and +222% in 1-2k BP -- so training on them drags the prior
towards recent dates regardless of what they do for the field. Fitting the field and the prior on different
subsets separates the two:

| field | prior | MAE |
| --- | --- | ---: |
| radiocarbon | radiocarbon | 858.5 |
| + contextual | + contextual | 881.2 |
| **+ contextual** | **radiocarbon** | **852.5** |
| radiocarbon | + contextual | 862.9 |

The contextual genomes **improve the field and damage the prior**, and the damage wins.

### But the improvement is not real

852.5 against 858.5 is 0.7%. Paired on the same genomes, bootstrapping over the 1,472 sites rather than over
genomes (errors are correlated within a site):

> MAE change **-6.0 y, 95% CI [-29.4, +16.9]**, Wilcoxon p = 0.26, better on **42%** of genomes.

The mean improved while the median genome got slightly worse. It is noise.

### Conclusion

Doubling the training data changes nothing, so **the bottleneck is not data volume**. The model's own
calibration is a more promising target: its nominal 90% intervals hold the truth 76-78% of the time in every
arm above. Worth noting for anyone extending this: the date prior is sensitive to *what the training set is
made of*, not just how large it is, and any expansion has to be checked against the prior as well as the field.
