# Posterior Multimodality & Admixture Control Study

1. `detect_peaks.py` detects posterior peaks (>= 5% mass within ±250 y) across site/study/block splits.
2. `flow_signal.py` tests whether multi-peaked posteriors track admixture once date and region are controlled (null result: partial ρ = −0.000, p = 0.97) and summarizes best-peak vs median MAE by peak count.

**Report claim backed:** Discussion — *"Where posteriors have several peaks, the best peak is far more accurate than just the median (420–486 vs 915–960), though the peaks are not able to indicate admixture once date and region are controlled."*

```sh
python studies/multimodality/detect_peaks.py
python studies/multimodality/flow_signal.py
```

Writes `results/studies/multimodality.csv` and `results/studies/flow_signal_summary.csv`.
