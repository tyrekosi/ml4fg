# GP-Bayes (`ml4fg`)

<!-- Placeholder README — replace with your own write-up before making the repo public. -->

Dating ancient genomes by inverting a spatiotemporal Gaussian-process ancestry field.

## Data

The project's data are in this Google Drive folder:
https://drive.google.com/drive/folders/1qWtn3KS_ShltDMfTTJcWoBSoNqN0T1sH?usp=sharing

See `data/README.md` for what is tracked here and where each file goes.

## Quick start (`uv`)

```sh
uv sync                           # create locked Python 3.12 environment
uv run gpbayes test               # run unit tests
uv run gpbayes fast               # tests + fast steps + all 14 figures + static explorer
uv run gpbayes all                # full rebuild from data/processed/
uv run gpbayes list               # see every pipeline step, study, and figure
uv run gpbayes interface --serve  # local consumer-DNA demo (127.0.0.1 only)
```

## Layout

- `gpbayes/` — installable Python package + `gpbayes` CLI runner
- `pipeline/` — core pipeline steps (`01_data.py` through `10_case_studies.py`)
- `studies/` — focused analyses (`knn_sensitivity`, `mobest_parity`, `sampling_structure`, `context_dates`, `priors_p3k14c`, `multimodality`, `outliers`, `mesolithic`)
- `figures/` — plot-only scripts (never fit models)
- `interface/` — local consumer-DNA server (`serve.py`) and static explorer builder (`build.py`)
- `docs/` — 5-step interactive GitHub Pages walkthrough & explorer (`tyrekosi.github.io/ml4fg`)
- `results/` — tracked tables and figures
- `tests/` — unit tests
