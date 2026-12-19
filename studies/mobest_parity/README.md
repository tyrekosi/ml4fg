# MOBEST Parity Study

Compares GP-Bayes's ancestry field against Schmid & Schiffels's `mobest` (v1.0.0) on identical inputs (`PC1-5`), identical 1 km site-grouped 5-fold CV, and a flat prior on both sides.

**Report claim backed:** Results — *"Ceteris paribus against MOBEST's field, our best field ties theirs (807 vs 806 years)."*

## Steps

1. Fit the per-PC Matérn-3/2 equal-area field in Python:
   ```sh
   python studies/mobest_parity/fit_field.py
   ```
2. Export inputs and run MOBEST in R (requires `mobest` in `.Rlib` or system R library):
   ```sh
   python studies/mobest_parity/export_mobest.py
   Rscript studies/mobest_parity/run_mobest.R --default-kernel
   ```
3. Run the paired site-cluster bootstrap comparison:
   ```sh
   python studies/mobest_parity/compare.py
   ```

Writes `results/studies/field_vs_mobest.csv`.
