# genetic_rg: genetic correlations between psychiatric disorders

SNP-based genetic correlations (LDSC), one row per disorder pair.

- `pgc2025_rg.csv` (`d1, d2, rg, se`): Grotzinger et al. 2025, *Nature*, "Mapping the genetic landscape across 14
  psychiatric disorders", doi:10.1038/s41586-025-09820-3, Supplementary Table 1. 14 disorders, 91 pairs.
- `grotzinger2022_rg.csv` (`d1, d2, rg`): Grotzinger et al. 2022, *Nature Genetics* 54:548-559,
  doi:10.1038/s41588-022-01057-4, Supplementary Table 2. 11 disorders, 55 pairs.
- Lee et al. 2019 (*Cell* 179:1469, doi:10.1016/j.cell.2019.11.020): the 20 pairs printed in Fig 1B are typed into
  `psy1/taxonomy.py` (`LEE2019`).

Disorder codes: AN, OCD, TS, SCZ, BIP, ASD, ADHD, PTSD, MD, ANX, CUD, AUD, NIC, OUD (2022 names AUT, MDD, ALCH are
mapped to ASD, MD, AUD). Extracted from `Raw/genetics/` by hand.
