# Data

## Tracked in this repository

- `data/processed/samples.parquet`, `features.parquet`, `pca_basis.npz`, `p3k14c_spd.npz` (~15 MB): preprocessed inputs needed to reproduce all models, studies, figures, and the interactive explorer without downloading raw AADR genotypes.
- `data/splits/folds.csv`: canonical 1 km site-grouped and publication-grouped 5-fold CV assignments.

## Raw data (not tracked; ~1.8 GB)

1. **AADR v66.p1 (`compatibility_HO`)**: download `v66.p1_compatibility_HO.{anno,geno,ind,snp}` from the Allen Ancient DNA Resource (Reich Lab, Harvard Dataverse) and place them in `data/aadr/`. Required only to rerun `pipeline/01_data.py`, `pipeline/02_features.py`, `pipeline/07_coverage.py`, `pipeline/08_fstats.py`, and `studies/outliers/run.py`.
2. **p3k14c + IntCal20** (for `studies/priors_p3k14c/build_prior.py`): run `bash data/fetch_external.sh` to download into `data/external/`.
