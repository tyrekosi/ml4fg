# External Archaeological Prior (p3k14c) Study

Replaces the AADR-derived spatial prior with an independent excavation-radiocarbon prior built from 69,313 IntCal20-calibrated dates in p3k14c (Bird et al. 2022).

**Report claim backed:** Discussion — *"We even went as far to create a prior built from 69,313 excavation radiocarbon dates using p3k14c, which ended up performing worse than a flat one (959 vs 892 years)."*

```sh
python studies/priors_p3k14c/build_prior.py   # requires data/external/ (see data/fetch_external.sh)
python studies/priors_p3k14c/evaluate.py      # uses data/processed/p3k14c_spd.npz + saved GP arrays
```

Writes `results/studies/p3k14c_summary.csv` and `results/studies/external_prior.csv`.
