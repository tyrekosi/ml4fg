# qpAdm Study (analysis only)

Formal admixture models (ADMIXTOOLS 2 qpAdm) next to the report's four-source NNLS ancestry proportions.
**Analysis only:** nothing here feeds GP-Bayes, its dates, or the explorer's posteriors. GP-Bayes uses PCs, and
the NNLS proportions are used only by the baselines.

## Modules

Each module is one question, defined in `config.py` (targets, the source pool rotated on the left, references
pinned on the right). Adding a module means adding an entry there; the three steps read it from there.

| Module | Pool | Targets |
| --- | --- | --- |
| `neolithic` | the report's four NNLS sources (WHG, Anatolia N, Yamnaya, Iran N) | 17 Neolithic/Chalcolithic groups + 2 non-farmer controls |
| `neolithic_outgroups` | the report's four sources, refitted with each of the 12 right-hand populations left out | the same groups |
| `neolithic_distal` | distal: WHG, EHG, CHG, Iran N, Anatolia N, Levant N, N African forager (≤ 3 sources) | the same groups |
| `bronze_iron` | proximal: WHG, Anatolia N, Yamnaya, Iran N, Levant N, N African forager (≤ 4), EHG + CHG right | 16 Bronze/Iron Age and Roman groups |
| `featured_distal` | distal (≤ 3) | the explorer's 18 featured genomes, one at a time, + the user's genome |
| `featured_proximal` | proximal (≤ 4) | featured genomes after ~5,500 BP + the user's genome |

Group targets use the group's radiocarbon-dated genomes. Single genomes get their own f2 statistics, so a
low-coverage genome does not thin the SNPs for the others; a featured genome that is also a source member is
removed from that source. The user's genome (`"consumer": True`) is called from the file named in the
git-ignored `interface/local.json` on the HO SNPs (~50k after dropping strand-ambiguous ones); its genotypes stay
in the git-ignored `data/qpadm/`, and only fitted weights are written to `results/`.

Models: every non-empty subset of the pool, with unused pool members moved to the right. Accepted if p > 0.05
and every weight is in [0, 1]. Outgroups and acceptance rule follow the earlier runs in the original repository.

## Steps

```sh
python studies/qpadm/run.py neolithic      # or each step:
python studies/qpadm/extract.py neolithic  # AADR -> data/qpadm/neolithic.{geno,snp,ind,json}
Rscript studies/qpadm/qpadm.R neolithic    # -> results/studies/qpadm/neolithic_models.csv
python studies/qpadm/compare.py neolithic  # -> results/studies/qpadm/neolithic_summary.csv
```

Needs the raw AADR files in `data/aadr/` and R with `admixtools`. Each module runs in under a minute on a
laptop; qpAdm here is CPU-bound and has no GPU path. The explorer shows accepted models
(`interface/admixture.py` -> `docs/data/admixture.json`).

## Findings so far

- **Neolithic.** The report's NNLS gives European farmers ~21% steppe ancestry. qpAdm with the same four
  sources and the same reference individuals gives ~4% (mostly within two standard errors of zero), and the
  most parsimonious accepted model for LBK, French and Iberian farmers is WHG + Anatolian farmer alone. This
  agrees with the report's f4-ratio check (~8%) and supports the bias described in Appendix B. Several groups
  (Ireland, Scotland, Sardinia, Denmark EN, Chalcolithic Anatolia) reject every model from these four sources,
  which points to ancestry the source set cannot express; later modules with wider pools test that.
- **Neolithic, outgroup robustness.** Across all 13 right-hand sets (the full set and each population left out),
  the report's four-source model gives the 16 farmer groups -5% to 13% steppe (mean 4%), never near the NNLS
  ~21%. WHG + Anatolian farmer passes under every set for LBK, Stuttgart, both French and both Spanish groups
  (`neolithic_outgroups_robustness.csv`).
- **Neolithic, distal pool.** WHG + Anatolian farmer is accepted for 9 of 16 farmer groups. Ireland, Scotland,
  Denmark EN, Sardinia N, the Romanian Chalcolithic and Turkey_C still reject every model. These are the largest
  groups (n = 13–38), where qpAdm has the most power, and Ireland/Scotland/Denmark likely need a more local
  hunter-gatherer source than the western WHG individuals used here.
- **Bronze and Iron Age.** Corded Ware, both Bell Beaker groups, Únětice, Etruscans and Imperial Serbia fit
  WHG + Anatolian farmer + Yamnaya; Levantine groups (Israel MLBA, Phoenician, Lebanon MBA) fit Levant/Anatolian
  farmer + Iranian farmer; Spain EBA and Punic Tunisia reject every proximal model.
- **Featured genomes.** Corded-Ware-era and later Europeans fit the three-way European model; the Phoenician and
  Ebla genomes fit Anatolian + Iranian farmer; Motya fits mostly Levantine ancestry with some WHG or North African
  (p 0.05–0.14). Trypillia, Loschbour and the Bell Beaker individual pass no distal model.
- **The user's genome** fits Anatolian farmer + Caucasus or Iranian ancestry (distal, p up to 0.45; proximal
  Anatolia N + Iran N ± a few % Yamnaya, p 0.08–0.24), typical of the present-day Levant. Low power: ~50k SNPs.
