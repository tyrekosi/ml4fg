# qpAdm Study (analysis only)

Formal admixture models (ADMIXTOOLS 2 qpAdm) next to the report's four-source NNLS ancestry proportions.
**Analysis only:** nothing here feeds GP-Bayes, its dates, or the explorer's posteriors. GP-Bayes uses PCs, and
the NNLS proportions are used only by the baselines.

## Modules

Each module is one question, defined in `config.py` (targets, the source pool rotated on the left, references
pinned on the right). Adding a module means adding an entry there; the three steps read it from there.

| Module | Question | Targets |
| --- | --- | --- |
| `neolithic` | With the report's own four sources (WHG, Anatolian farmer, Yamnaya, Iranian farmer), does qpAdm reproduce the NNLS split? | 17 Neolithic/Chalcolithic groups + 2 non-farmer controls |

Models: every non-empty subset of the pool, with unused pool members moved to the right. Accepted if p > 0.05
and every weight is in [0, 1]. Outgroups and acceptance rule follow the earlier runs in the original repository.

## Steps

```sh
python studies/qpadm/run.py neolithic      # or each step:
python studies/qpadm/extract.py neolithic  # AADR -> data/qpadm/neolithic.{geno,snp,ind,json}
Rscript studies/qpadm/qpadm.R neolithic    # -> results/studies/qpadm/neolithic_models.csv
python studies/qpadm/compare.py neolithic  # -> results/studies/qpadm/neolithic_vs_nnls.csv
```

Needs the raw AADR files in `data/aadr/` and R with `admixtools`. The whole module runs in under a minute;
qpAdm here is CPU-bound and has no GPU path.

## Findings so far

- **Neolithic.** The report's NNLS gives European farmers ~21% steppe ancestry. qpAdm with the same four
  sources and the same reference individuals gives ~4% (mostly within two standard errors of zero), and the
  most parsimonious accepted model for LBK, French and Iberian farmers is WHG + Anatolian farmer alone. This
  agrees with the report's f4-ratio check (~8%) and supports the bias described in Appendix B. Several groups
  (Ireland, Scotland, Sardinia, Denmark EN, Chalcolithic Anatolia) reject every model from these four sources,
  which points to ancestry the source set cannot express; later modules with wider pools test that.
