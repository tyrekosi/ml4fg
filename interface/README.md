# GP-Bayes Interactive Interface

Split into two modes:

1. **Static GitHub Pages explorer (`docs/index.html`)** — runs entirely in the browser with no Python server.
   - `python interface/build.py` exports `results/web/field_grid.npz` and `results/web/samples.parquet` to `docs/data/`.
   - The browser performs Bayesian inversion directly in JavaScript: pick any of the 4,238 directly dated genomes to view its flat-prior and spatial-prior date posteriors, and drag or click the findspot on the map to watch the counterfactual date posterior shift in real time.
   - Enable GitHub Pages on `main` → `/docs` to publish at `tyrekosi.github.io/ml4fg`.

2. **Local consumer-DNA server (`interface/serve.py`)** — runs strictly on `127.0.0.1` so personal 23andMe / AncestryDNA / MyHeritage exports never leave your machine and can be projected against `data/processed/pca_basis.npz`.
   ```sh
   python interface/serve.py
   ```
   Optionally copy `local.example.json` to `local.json` (git-ignored) to prefill a local genotype path.

> **Evaluation note:** Both modes use a GP field fit on all 4,238 directly dated individuals with nothing held out. They are for exploration and illustration, not evaluation — held-out cross-validation results are in `results/table_cv.csv` and `results/validation/`.
