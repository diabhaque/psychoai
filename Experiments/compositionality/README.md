# compositionality: do the concept vectors add up like the doc's "pathology + X = Y" ideas?

**Status:** Part A run 15 Dec 2026 (plan committed before the run, 6c4f184). Part A runs on a laptop; Part B (steering) on the cluster.  ·  **Owner:** <name>

Background: Google Doc "Concept Vectors in Psychology - Brainstorming", tab *Experiments > SchizoType cluster*
("Pathology vector + Denial vector + ... = ...", "is magical thinking a lesser magnitude form of psychosis?", "is
there a common pathology vector added to different symptom vectors?") and the genetics papers (*Papers* tab).

Concept vectors live in a space where you can add and subtract them. A difference such as
`r/leaves - r/trees` ("quitting cannabis" minus "enjoying cannabis") is itself a direction. The hypotheses below
become tests of whether such directions line up, and whether adding them to one community lands near another.
Differences between two communities do not depend on the grand mean we subtract, so these tests do not depend on that
choice.

## Hypotheses (each with a prediction fixed in advance)
**H1. Magnitude: magical thinking is a weaker form of persecutory or psychotic thinking.**
Let the persecutory direction be `psy` = mean(Gangstalking, TargetedIndividuals, OTIR, targetedenergyweapons) minus
mean(general controls: CasualConversation, offmychest). For each other community, `d` = community minus general controls.
*Prediction:* the New Age communities (astrology, Crystals, energy_work, Reiki, herbalism, spirituality, homeopathy)
point the same way as `psy` (mean cosine higher than random groups of 7 other communities, permutation 10,000x).
Their length along `psy` is between 0 and 1 times that of `psy` ("same direction, smaller").
The same is computed with r/schizophrenia as the psychosis direction, and for the conspiracy group as a comparison.

**H2. A common pathology vector.**
`p` = mean(depression, Anxiety, SuicideWatch, BPD, selfharm) minus general controls. It is defined from communities
that are **not** used in the tests below, so it is not circular. Five clinical communities are paired with a
same-topic non-clinical community, fixed in advance:
EDAnonymous / loseit, leaves / trees, Fibromyalgia / rheumatoid, Morgellons / eczema, OpiatesRecovery / opiates.
- *H2a:* the five "pathology differences" (clinical minus matched) point the same way. The test is their mean
  pairwise cosine against 10,000 random sets of five pairs.
- *H2b:* each difference points along `p`. The test is its cosine with `p` against the same random pairs.
- *H2c, the addition test:* `matched + p` lands nearer the clinical community than `matched` alone. For example,
  is `loseit + p` closer to EDAnonymous? Score = rank of the clinical community among all 74 others (1 = nearest;
  about 37 = chance). A second version replaces `p` with the mean of the other four differences (leave one out),
  which is the classic analogy test.

**H3. The doc's named compositions.**
- *Diet and weight + self-harm = eating disorder:* `loseit + (selfharm - controls)`. Where do the eating-disorder
  communities rank?
- *Substance use + self-harm = addiction:* `trees + (selfharm - controls)` gives the rank of leaves;
  `opiates + (selfharm - controls)` gives the rank of OpiatesRecovery.
- *Psychosis + denial = persecutory delusion* (Notes 5, insight): `schizophrenia + denial`, using the defence
  vector for denial from `defenses_v2` (same model and layer; unit vectors, equal weight). The score is the gain in
  cosine with the persecutory group. The null is the same gain for the other 30 defence and style vectors: does
  denial move schizophrenia toward gangstalking more than most other defences do?

**H4. Link to genetics (the "inherited general propensity" idea).**
For the 14 PGC 2025 disorders (same subreddits as `genetics_taxonomy`): loading of each disorder's vector on the first
principal component of the 14, against its genetic generality (mean rg with the other 13). *Prediction:* positive
Spearman correlation, with a permutation p. n = 14, so only a large effect is detectable.

Not testable with current data: "trauma + psychopathy = no PTSD" (no antisocial / psychopathy community). That needs
a new subreddit download first.

## Data
`concept_vectors_v1` (`vectors_ext`, 75 subreddits), `genetic_rg` (H4), defence vectors from
`Experiments/defenses/Results/defenses_v2/vectors_L*.npz` (H3, denial). **Primary setting, fixed in advance:**
qwen, posts + comments, layer 20. qwen_abl and layers 12, 24 are reported in `compose_results.csv`. Defence vectors
exist only for qwen, so the denial test runs only on qwen.

## Part B: causal check by steering (cluster, after Part A)
Text-space arithmetic only shows geometry. To check that the sum *means* what we think, steer the model with
`loseit + p`, `trees + p` and `schizophrenia + denial` (same recipe as `steering`). Then ask the existing TF-IDF
classifier (`psy1.steer_eval`) which subreddit the outputs resemble. This needs a small option in `psy1/steer.py`
to read arbitrary vectors from a file. Add it only if Part A shows something worth checking.

## How to run
```bash
python scripts/get_data.py concept_vectors_v1 genetic_rg
python -m psy1.compose            # -> Results/compose_results.csv, summary.txt, h1_magnitude_L20.png
```

## Results
`summary.txt` (primary setting), `compose_results.csv` (every setting and test), `h1_magnitude_L20.png` (cosine with
the persecutory direction vs length along it, one point per community).

## Findings
First run, 15 Dec 2026. Primary setting: qwen, both, layer 20. All settings agree within a few hundredths
(`compose_results.csv`).
- **H1, partly supported, with a major caveat.** New Age communities point along the persecutory direction:
  mean cosine 0.44 (p = 0.013 against random groups of 7), at about half its length (0.50). Conspiracy communities
  are almost on it (cosine 0.83, length 0.95). There is no alignment with the r/schizophrenia direction (p = 0.84).
  **Caveat:** in `h1_magnitude_L20.png` all 75 communities fall on one line. The persecutory direction is close to
  the main axis of the whole space, which runs from first-person distress to topic-focused, informational text.
  "Same direction, smaller length" may therefore mean "less personal, more about a belief system" rather than "weak
  psychosis". Next step: remove that axis (or use first-person-only text, `reddit_v2`) and test again.
- **H2, weak support for a common pathology vector.**
  - The five clinical-minus-matched differences point somewhat the same way: mean cosine 0.20, p = 0.045.
  - Their alignment with `p` is 0.27 (p = 0.07).
  - Adding `p` moves the matched community toward the clinical one in 3 of 5 pairs:
    - loseit → EDAnonymous, rank 7 → 3;
    - trees → leaves, rank 29 → 9;
    - opiates → OpiatesRecovery, rank 2 → 1.
  - Fibromyalgia was already nearest at rank 1, so `p` adds nothing there.
  - Morgellons gets worse (7 → 11), which fits the idea that Morgellons is not distress-framed.
- **H3, named compositions.**
  - **Diet and weight + self-harm moves toward the eating-disorder communities.** EDAnonymous goes 7 → 2,
    AnorexiaNervosa 11 → 3, EatingDisorders 10 → 5; proED does not improve (2 → 6). Cannabis + self-harm → leaves:
    28 → 17. Opiates + self-harm → OpiatesRecovery: 2 → 1.
  - **Psychosis + denial is not supported.** Adding denial moves schizophrenia *away* from the persecutory group
    (rank 24 of 31). The defences that move it toward the group are omnipotence (+0.31) and intellectualization
    (+0.23). This matches the grandiose and intellectualizing profile found in `defenses`.
- **H4, not supported as specified.** The first principal component of the 14 disorders turned out to be a
  substance-recovery vs everything-else axis, not a general factor. Its loadings do not track genetic generality
  (rho = −0.22, p = 0.78, n = 14). A loading on `p` instead of PC1 would be a better measure of "general
  pathology". It would be exploratory now, because the plan named PC1.
