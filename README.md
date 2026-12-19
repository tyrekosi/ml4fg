# GP-Bayes (`ml4fg`)

<!-- Placeholder README — replace with your own write-up before making the repo public. -->

Dating ancient genomes by inverting a spatiotemporal Gaussian-process ancestry field.

## Quick layout

- `gpbayes/` — installable Python package (`pip install -e .`)
- `pipeline/` — core report steps (`01_data.py` through `10_case_studies.py`)
- `studies/` — report-backing analyses (`knn_sensitivity`, `mobest_parity`, `sampling_structure`, `context_dates`, `priors_p3k14c`, `multimodality`, `outliers`, `mesolithic`)
- `figures/` — plot-only scripts (never fit models)
- `interface/` — local consumer-DNA demo (`serve.py`) and static explorer builder (`build.py`)
- `docs/` — static GitHub Pages explorer (`tyrekosi.github.io/ml4fg`)
- `results/` — tracked tables and figures
- `tests/` — unit tests (`python -m unittest discover tests`)
