# Calibration Study (analysis only)

The report's posterior is overconfident: its nominal 90% intervals hold the truth 77.8% of the time on the
site split and 72.6% on the publication split. **Nothing here changes the report or the explorer.**

```sh
python studies/calibration/correlated_pcs.py   # rules out the obvious cause      (~70 s, caches arrays)
python studies/calibration/heavy_tails.py      # finds the real one               (~2 s)
python studies/calibration/verify.py           # significance, and nu by log score (~6 s)
python studies/calibration/robustness.py       # site and publication splits      (~70 s)
```

## What was already there

`pipeline/06_harder_splits.py` already fits a temperature out of fold, and it already works: coverage
77.8% -> 90.2%. The report does not use it because it costs 74 years of MAE (825.8 -> 899.5) and makes
intervals 71% wider. A scalar temperature divides *all* the evidence equally, so it widens the
well-behaved majority in order to cover a badly-behaved few.

## The first hypothesis was wrong

The fitted temperature is T = 4.5 against K = 5 PCs, which looks exactly like "five correlated PCs counted
as five independent observations" -- the likelihood is documented as "independent Gaussians over PCs (naive
Bayes)". It is not that. The residual correlations are small (largest PC1-PC4 = 0.63, rest below 0.25) and
the eigenvalues imply **4.09 effectively independent PCs of 5**. A multivariate-normal likelihood using the
out-of-fold residual correlation made things slightly worse (MAE 825.8 -> 856.9) and only moved the
temperature from 4.5 to 3.5.

## What is actually wrong

The residuals at the true date, z = (y - mu)/sd, say it plainly:

| | PC1 | PC2 | PC3 | PC4 | PC5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| var(z), should be 1.0 | 0.98 | 1.13 | 0.87 | 0.93 | **2.66** |

and per genome, chi2 on 5 degrees of freedom has **mean 6.57** (expected 5.0) but **median 2.46**
(expected 4.35).

Two faults, neither of them uniform overconfidence:

- **PC5's predictive sd is too small by 1.63x**, so it contributes far more evidence than it has earned.
  (The report's own `pipeline/06` already finds that simply dropping PC5 improves everything.)
- **The error distribution is heavy-tailed.** Most genomes fit *better* than the model claims; a minority
  fit far worse. Under a Gaussian likelihood those few large residuals become astronomically small
  densities, which is what drags a single fitted temperature to 4.5.

## The fix

Fitted out of fold with the report's own cross-fitting machinery, so nothing is tuned on the fold it is
scored on:

- **rescaled** a per-PC factor `c_k` making var(z_k / c_k) = 1
- **student-t** a Student-t likelihood in place of the Gaussian, degrees of freedom by maximum likelihood on
  training residuals (nu ~ 7.5, stable across folds)

`c = 1` and `nu -> inf` recover the report's likelihood exactly.

| split | variant | MAE | within 500 y | cov90 | width90 | CRPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| site | base (report) | 825.8 | 50.9% | 77.8 | 2,789 | 613.2 |
| site | base + temp | 899.5 | 44.0% | **90.2** | 4,776 | 673.7 |
| site | **rescaled + student-t** | **782.2** | **52.4%** | 80.3 | 2,900 | **572.4** |
| site | rescaled + student-t + temp | 830.9 | 47.4% | 88.5 | 4,091 | 612.9 |
| study | base (report) | 1,084.0 | 37.0% | 72.6 | 2,858 | 780.1 |
| study | base + temp | 1,178.7 | 28.2% | **91.2** | 5,215 | 815.0 |
| study | **rescaled + student-t** | **1,070.9** | 36.5% | 78.2 | 3,089 | **746.6** |
| study | rescaled + student-t + temp | 1,116.4 | 31.6% | 89.5 | 4,591 | 761.1 |

Two things worth taking from this:

1. **Rescaled + Student-t improves accuracy, calibration and CRPS together**, on both splits, while widening
   intervals by only 4%. Unlike the temperature, nothing is traded away.
2. **If nominal coverage is what you want**, rescaled + student-t + temp dominates the report's existing
   option: 88.5% coverage at MAE 830.9, against base+temp's 90.2% at MAE 899.5.

### Is it real?

Paired on the same genomes, bootstrapped over the 1,472 sites rather than over genomes (errors are
correlated within a site):

> **MAE -43.6 y, 95% CI [-59.0, -29.0], Wilcoxon p = 7e-18.**

28% of genomes are unchanged; of those that move, 58% improve, by more than the rest lose (mean gain 240 y
over 1,767 genomes, mean loss 186 y over 1,286). Every summary improves: MedAE 483 -> 459, 95th percentile
error 2,623 -> 2,435, 99th 4,433 -> 4,024, within 500 y 50.9% -> 52.4%, over 2,000 y 9.7% -> 9.0%.

For contrast, the data-expansion study's apparent 6-year gain had CI [-29.4, +16.9] and p = 0.26. This one
is a different kind of result.

### One thing not to use

`verify.py` also fits nu by held-out log score instead of by maximum likelihood. It scores marginally better
(MAE 779.1) but **nu hits the lower bound of 2.1 in all five folds**, so it is not an identified optimum --
the objective is being driven by a few catastrophic genomes and simply wants the heaviest tail available.
The maximum-likelihood nu (~7.5, interior and stable across folds) is the one to use.

## The rest of the gap is in the prior, and how much so depends on the split

With the rescaled Student-t held fixed, the *flat* prior gives 85.1% coverage and the spatial prior 80.3%:
the spatial prior buys 30 years of MAE and costs five points of coverage. Nothing about it is fitted --
`spatial_log_prior` is a kernel density over training dates with fixed bandwidths and a uniform floor -- so
there is no reason its sharpness should be right. `prior_weight.py` fits how far to trust it, out of fold:

    posterior  ∝  likelihood  x  prior ** w

| split | variant | w | MAE | cov90 | CRPS |
| --- | --- | ---: | ---: | ---: | ---: |
| site | base (report) | 1.00 | 825.8 | 77.8 | 613.2 |
| site | rescaled + student-t | 1.00 | 782.2 | 80.3 | 572.4 |
| site | + fitted prior weight | **0.76** | 781.2 | 80.4 | 572.8 |
| study | base (report) | 1.00 | 1,084.0 | 72.6 | 780.1 |
| study | rescaled + student-t | 1.00 | 1,070.9 | 78.2 | 746.6 |
| study | + fitted prior weight | **0.27** | **1,043.3** | **82.0** | **721.5** |

On the site split w comes out near 1 (0.70-1.08 across folds) and fitting it changes nothing. On the
publication split it comes out at 0.27 (0.21-0.37) and is worth another 28 years of MAE and 3.9 points of
coverage. That is the right behaviour rather than a quirk: holding out whole studies means the training
set's dates near a place are a worse guide to the held-out study's dates, because labs differ in which
periods and places they sample, and the fitted weight detects it. Anyone applying this model to genomes
from a new study -- which is the realistic case -- should be downweighting the prior.

**The SNP-count variance term does not help**, even combined with the Student-t (780.7 against 781.2 on
site, 1,043.7 against 1,043.3 on study). `pipeline/06` found the same thing for it alone; it was not simply
being held back by the Gaussian.

## Where this leaves it

| split | | MAE | cov90 | CRPS |
| --- | --- | ---: | ---: | ---: |
| site | report | 825.8 | 77.8 | 613.2 |
| site | best here | **781.2** | 80.4 | **572.8** |
| study | report | 1,084.0 | 72.6 | 780.1 |
| study | best here | **1,043.3** | **82.0** | **721.5** |

Coverage is still short of nominal on the site split (80.4 against 90), so some tail remains unexplained.
Everything above is a likelihood-and-prior change on top of the report's own fitted field: no new data, and
the GP itself is untouched. Given that doubling the training set did nothing (see `studies/data_expansion`),
the next thing worth trying is the field rather than what is layered on it -- a non-stationary or
non-separable space-time kernel, since the current one assumes ancestry changes at the same spatial scale in
every millennium.
