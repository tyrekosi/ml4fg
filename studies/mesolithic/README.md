# Mesolithic Flat-Prior Check

Checks whether GP-Bayes's advantage on the oldest individuals (>8,000 BP) reflects genuine tail signal or the flat prior centering uncertain posteriors at 5,000 BP (older than the 3,775 BP dataset median).

**Report claim backed:** Results — *"Flat-prior GP-Bayes does much better on the oldest samples ... largely the flat prior centering uncertain posteriors on 5,000 BP, older than the actual data's 3,775 BP median."*

```sh
python studies/mesolithic/run.py
```

Writes `results/studies/mesolithic_check.csv`.
