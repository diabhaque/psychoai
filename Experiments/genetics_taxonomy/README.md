# genetics_taxonomy: does text similarity follow genetics, DSM and HiTOP?

**Status:** done for layers 12/20/24; all-layer curve pending (Dec 2026)

## Question
Are disorders whose communities write similarly also genetically correlated? And does a transdiagnostic taxonomy
(HiTOP spectra) explain text similarity beyond DSM-5-TR chapters?

## Data
`concept_vectors_v1` (`vectors_ext`, 75 subreddits), `genetic_rg`. Disorder -> subreddit mapping in
`psy1/taxonomy.py` (`SUB`, alternative `SUB_ALT`); DSM chapter and HiTOP spectrum per subreddit in `LAB`.
Papers: Grotzinger 2025 *Nature* doi:10.1038/s41586-025-09820-3 (primary, 14 disorders, five genomic factors);
Grotzinger 2022 *Nat Genet* doi:10.1038/s41588-022-01057-4 (11); Lee 2019 *Cell* doi:10.1016/j.cell.2019.11.020 (8).

## Method
1. Mantel test: correlation over disorder pairs between text cosine and genetic rg; null = shuffling disorder labels
   (10,000 permutations). Also within- minus between-genomic-factor cosine. Every model / kind / layer / mapping is
   reported (no picking).
2. QAP regression over 41 clinical subreddits: pairwise cosine on "same DSM chapter" and "same HiTOP spectrum".

## How to run
```bash
python scripts/get_data.py concept_vectors_v1 genetic_rg
python -m psy1.taxonomy      # all tests -> Results/summary.txt, genetics_results.csv, plots
python -m psy1.taxplots      # split RSM (text above the diagonal, genes below)
```
All-layer curve: `sbatch cluster/layerwise.sbatch`, then `python -m psy1.layerwise plot`.

## Results
`summary.txt` (all numbers), `genetics_results.csv` (every setting), `genetic_pairs_*_L20.csv`,
`genetic_vs_text_*_L*.png` (heatmaps + scatter), `rsm_split_pgc2025_L*.png`.

## Findings
- PGC 2025, 14 disorders, qwen, posts + comments, layer 20: Mantel r = 0.48, rho = 0.46 (p < 0.001, 91 pairs).
  Same for the abliterated model; layer 12 r = 0.51, layer 24 r = 0.53. Leaving out any one disorder: r = 0.41-0.54.
  Alternative subreddit mapping: r = 0.29 (p = 0.03).
- Disorders on the same genomic factor are closer in text (+0.26 cosine, p < 0.001).
- Replications are weaker: Grotzinger 2022 r = 0.30 (p = 0.05), Lee 2019 r = 0.32 (p = 0.08, 20 pairs only).
- Disagreements: genes link ADHD with PTSD and depression, text does not; text links anorexia, OCD and bipolar
  (shared distress register) and the substance-recovery communities more than genes do.
- DSM vs HiTOP: DSM chapter explains 14% of pairwise similarity, HiTOP spectrum 15%, both 19%; among pairs from
  different DSM chapters, same-HiTOP pairs are closer (+0.22, p < 0.001).
