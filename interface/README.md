# GP-Bayes Interactive Interface

Split into two modes:

1. **Static GitHub Pages explorer (`docs/index.html`)** — runs entirely in the browser with no Python server.
   - Mirrors the 5-step Motya walkthrough (`1/5` findspot → `2/5` likelihood → `3/5` spatial prior → `4/5` posterior with median & 90% interval → `5/5` counterfactual place shift), then lets you drag the pin anywhere across Europe or search all 4,238 directly dated genomes.
   - Rebuild static data from the pipeline's exported field grid:
     ```sh
     uv run gpbayes interface
     ```
   - Enable GitHub Pages on `main` → `/docs` to publish at `tyrekosi.github.io/ml4fg`.

2. **Local consumer-DNA server (`interface/serve.py`)** — runs strictly on `127.0.0.1` so personal 23andMe / AncestryDNA / MyHeritage exports never leave your machine and can be projected against `data/processed/pca_basis.npz`.
   ```sh
   uv run gpbayes interface --serve
   ```
   Optionally copy `local.example.json` to `local.json` (git-ignored) to prefill a local genotype path.

> **Evaluation note:** Both modes use a GP field fit on all 4,238 directly dated individuals with nothing held out. They are for exploration and illustration, not evaluation — held-out cross-validation results are in `results/table_cv.csv` and `results/validation/`.
