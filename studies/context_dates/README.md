# Context-Dated Training Study

Tests whether adding the 4,418 archaeologically (context-)dated individuals to GP-Bayes training improves dating accuracy or calibration on the same 4,238 held-out direct-dated individuals, with leakage control (1 km site linkage over the union so no context-dated individual from a test site enters training).

**Report claim backed:** Results (Limits) — *"adding the 4,418 context-dating individuals changes our MAE by only 4.5 years, though it does improve calibration, taking the 90% coverage from 81.8% to 84.1%."*

```sh
python studies/context_dates/run.py
```

Writes `results/studies/context_dates.csv` and `results/studies/context_dates_bootstrap.csv`.
