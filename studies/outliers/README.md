# Genetic Outlier / Misfit Study

Evaluates GP-Bayes's misfit score ($\sum_{k=1}^5 z_k^2$ at findspot and true date) on 275 training-withheld AADR-labelled genetic outliers (`-o`/`_o`/`outlier`) vs the 4,238 held-out analysis individuals.

**Report claim backed:** Discussion — *"On our training-withheld 275 AADR-labelled genetic outliers, this misfit score reaches AUC 0.723."*

```sh
python studies/outliers/run.py
```

Writes `results/studies/outlier_migrants.csv`.
