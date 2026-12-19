# GP-Bayes Interactive Interface

Split into two modes:

1. **Static GitHub Pages explorer (`docs/index.html`)**: runs entirely in the browser.
   - Follows the five-slide Motya walkthrough (findspot, likelihood, prior, posterior, another place), then any of the 4,238 radiocarbon-dated genomes.
   - Held out like the report: each genome is read through a GP field and spatial prior fit without its site fold. At the true findspot the page uses the exact held-out likelihood, so its medians and intervals match `results/oof_predictions.parquet`; a moved pin reads the same fold's field from a 1° x 250-year grid.
   - Extra genomes that were never in training (e.g. a consumer genome) go in `interface/extra_genomes.json`: five PCs from `gpbayes.consumer.project_consumer`, a findspot and labels, never genotypes. They are read through a field fit on all 4,238 dated genomes (fold 5).
   - Rebuild: `uv run gpbayes interface` (runs `export_fields.py` if the fold fields are missing, then `build.py`). Check against the report with `uv run python interface/verify_explorer.py`.
   - Enable GitHub Pages on `main` → `/docs` to publish at `tyrekosi.github.io/ml4fg`.

2. **Local consumer-DNA server (`interface/serve.py`)** — runs strictly on `127.0.0.1` so personal 23andMe / AncestryDNA / MyHeritage exports never leave your machine and can be projected against `data/processed/pca_basis.npz`.
   ```sh
   uv run gpbayes interface --serve
   ```
   Optionally copy `local.example.json` to `local.json` (git-ignored) to prefill a local genotype path.

> **Evaluation note:** the static explorer is held out (see above). The local server still uses a field fit on all 4,238 genomes, so treat it as illustration.
## Map data

`docs/data/land.json` is Natural Earth's 110 m land polygons (naturalearthdata.com, public domain), clipped to
the field's bounding box and rounded to 2 decimal places (22 KB, 13 rings).

## mobest fields

`docs/data/mobest_fold*.bin` are the same grid and site folds computed with the real `mobest` package
(Schmid & Schiffels 2023, v1.0.0) at its default kernel, so the map can be drawn from either field:

```sh
python interface/mobest/export_inputs.py   # -> results/web/mobest/{individuals,grid,time}.csv
Rscript interface/mobest/fields.R          # -> results/web/mobest/fold{0..5}.bin   (~5 min)
python interface/build.py                  # packs them into docs/data/
```

Needs `mobest` in `.Rlib` (see studies/mobest_parity). The explorer falls back to the GP-Bayes field alone when
these files are absent.
