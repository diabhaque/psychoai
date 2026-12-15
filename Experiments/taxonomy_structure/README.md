# taxonomy_structure: what taxonomy do the concept vectors suggest, and how does it compare with DSM-5-TR and HiTOP?

**Status:** planned (Dec 2026). Plan fixed before running. Part A runs on a laptop; Part B needs new data.  ·  **Owner:** <name>

Background: Google Doc "Concept Vectors in Psychology - Brainstorming". This experiment covers the tab *Hypotheses /
Questions* ("is the current diagnostic framework correct?", "does the DSM reflect the natural landscape?") and the
Notes on hierarchy (note 7), insight (note 5) and confounds (*Dataset > Preprocessing*).

`genetics_taxonomy` already asked a **top-down** question: given the DSM and HiTOP labels, do they predict which
communities are similar? (DSM chapter R² = 0.14, HiTOP spectrum 0.15, both 0.19.) This experiment asks the
**bottom-up** question: **if we let the vectors group themselves, what groups and levels emerge, and which manual
do they resemble more?**

## Questions
1. **Bottom-up groups.** Clustering the 41 clinical communities without any labels: do the clusters match DSM
   chapters or HiTOP spectra better? If they match HiTOP better, the text supports a dimensional, transdiagnostic
   taxonomy. If they match neither, the text has its own structure, which we describe.
2. **Stability.** Are those clusters the same for posts and comments, the normal and abliterated models, and
   layers 12/20/24? A taxonomy that changes with these choices is not worth interpreting.
3. **Hierarchy.** HiTOP is a hierarchy: spectra sit inside superspectra (e.g. internalizing and somatoform both sit
   under "emotional dysfunction"). Do pairs in different spectra but the same superspectrum sit closer than pairs
   that share neither?
4. **Insight / label acceptance** (Notes 5). Do communities that reject a diagnostic framing (gangstalking,
   Morgellons) group by that stance rather than by DSM chapter? *Needs labels from the clinician first (Part B).*

## Data
- `concept_vectors_v1` (`vectors_ext`, 75 subreddits). The 41 clinical communities and their DSM-5-TR chapter and
  HiTOP spectrum come from `LAB` in `psy1/taxonomy.py` (the same labels as `genetics_taxonomy`, so the two experiments
  are comparable). HiTOP superspectra follow Kotov et al. 2021.
- **Primary setting, fixed in advance:** model `qwen`, posts + comments, layer 20. Every other setting
  (qwen_abl; layers 12, 24; posts only; comments only) is computed and reported in `structure_results.csv`.

## Method (Part A: laptop)
1. **Clustering.** Average-linkage hierarchical clustering on cosine distance between the 41 unit vectors. Cut the
   tree at k = number of DSM chapters (11), and separately at k = number of HiTOP spectra (5). Agreement =
   adjusted Rand index (ARI: 0 = chance, 1 = identical). Null: shuffle the labels across communities (10,000x),
   which keeps the group sizes. Report ARI with DSM and HiTOP at both cuts.
2. **Stability.** ARI between the clusterings from different settings (posts vs comments, qwen vs qwen_abl,
   layer 12 vs 20 vs 24). We call clusters stable if posts vs comments ARI is at least 0.5 (fixed in advance).
3. **Hierarchy.** QAP regression of pairwise cosine on "same spectrum" and "same superspectrum" (node permutation,
   5,000x). Key contrast: among pairs in different spectra, same superspectrum minus different superspectrum.
   Caveat, known in advance: in our data only internalizing + somatoform share a superspectrum, and the somatoform
   group is just r/Fibromyalgia and r/cfs, so this test has little power.
4. **Map of all 75 communities** (descriptive, no test): the same clustering drawn as a dendrogram, coloured by
   the doc's 14 groups, to show where controls, conspiracy, New Age and gender communities fall.

## Part B: needs new data or labels (not run yet)
- **Insight labels.** The clinician labels each of the 75 communities as *accepts a diagnostic or help-seeking
  frame* / *rejects it* / *not clinical*, **before** looking at the results. Labels go in this README and in a dict
  in `psy1/structure.py`, then run QAP: does "same insight status" explain similarity beyond DSM and HiTOP?
- **Confounds** (*Dataset > Preprocessing* tab). First vs third person, and seeking treatment vs not. Make
  `Datasets/Preprocessed/reddit_v2` (each text labelled for perspective and help-seeking by an LLM classifier,
  checked against about 200 hand labels), keep first-person texts only, rebuild the vectors on the cluster as
  `concept_vectors_v2`, and rerun this experiment and `genetics_taxonomy` on v2. If the structure survives, it is not
  just "who is speaking".
- **Personality instruments** (Notes 6, 8). Project the vectors onto directions built from MMPI / CPI / SCID item
  wording. This is a separate experiment once the item texts are collected.

## How to run
```bash
python scripts/get_data.py concept_vectors_v1
python -m psy1.structure          # -> Results/structure_results.csv, summary.txt, dendrogram_*.png
```

## Results
`summary.txt` (all numbers, primary setting first), `structure_results.csv` (every setting), `dendrogram_clinical_L20.png`
(41 clinical communities, DSM and HiTOP colour bars), `dendrogram_all_L20.png` (75 communities, doc groups).

## Findings
Not run yet.
