# steering: do the concept vectors make the model write like the community?

**Status:** done (Nov 2026)

## Question
If we add a community's concept vector to the model's activations while it writes about something neutral, does the
text come to resemble that community? This checks that the vectors carry the community's content and style.

## Data
`concept_vectors_v1/<model>/both/vectors_L20.npz`; neutral prompts in `psy1/steer.py`; for the check, the real texts
in `reddit_v1/posts.jsonl`.

## Method
At layer 20, add strength x (median token norm) x unit vector at every position; strengths 0.25-1.0; 5 random
directions as controls. An independent TF-IDF classifier trained only on real texts (held-out authors: top-1 accuracy
0.57 over 68 subreddits) ranks which subreddit each generated text looks like.

## How to run
Cluster: `sbatch cluster/steer.sbatch qwen` (generation + evaluation).

## Results
`Results/<model>.jsonl` (generated texts, synthetic), `eval_<model>.csv`, `summary_<model>.txt`.

## Findings (qwen)
Median rank of the steering subreddit among 68: 22 at strength 0.25, 4 at 0.5, 1 at 0.75 and 1.0 (unsteered or
random-direction baseline: 34). At 0.75, 59% of texts are classified as exactly that subreddit and 82% as its group;
text stays varied (distinct-2 0.95 vs 0.97 random).
