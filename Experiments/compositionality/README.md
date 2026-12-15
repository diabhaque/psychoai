# compositionality: do the concept vectors add up like the doc's "pathology + X = Y" ideas?

**Status:** planned (Dec 2026). Plan fixed before running. Part A runs on a laptop; Part B (steering) on the cluster.  ·  **Owner:** <name>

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
Not run yet.
