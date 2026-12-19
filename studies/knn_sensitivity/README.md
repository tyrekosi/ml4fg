# kNN Sensitivity Study

Checks whether the location-only baseline (`Location only (kNN, k=15)`) depends on the choice of `k`.
Evaluates distance-weighted kNN on `(lat, lon)` over the canonical 1 km site-grouped 5-fold CV for `k` in `[5, 10, 15, 25, 50, 100, 150, 200]`.

**Report claim backed:** Methods — *"Across k = 5–200 the location-only error stays between 1,406 and 1,546 years."*

```sh
python studies/knn_sensitivity/run.py
```

Writes `results/studies/knn_sensitivity.csv`.
