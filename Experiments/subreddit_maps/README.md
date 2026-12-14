# subreddit_maps: the space of community concept vectors

**Status:** done (Nov 2026)

## Question
What does the geometry of the 68 subreddit concept vectors look like: do communities cluster by diagnosis, by
transdiagnostic dimensions, or by topic and register?

## Data
`concept_vectors_v1` (made from `reddit_v1` -> `qwen_states_v1`); models `qwen`, `qwen_abl`, `qwen_vl`; posts,
comments, both; layers 12, 20, 24.

## How to run
```bash
python scripts/get_data.py concept_vectors_v1
python -m psy1.maps qwen both 20 --from-vectors     # t-SNE, PCA and cosine plots from the saved vectors
python -m psy1.ordered 20                           # cosine matrix with similar groups next to each other
```
New vectors (new subreddits, layers or models) need the cluster: `cluster/extract.sbatch`, `cluster/maps.sbatch`.

## Results
`Results/<model>/<kind>/`: `tsne_subreddits_L*.png`, `pca_subreddits_L*.png`, `cosine_L*.png`,
`cosine_clustered_L20.png` (qwen), `tsne_texts_L*.png` (single texts; only where states were available).

## Findings
- Communities of the same condition family sit together (e.g. the gangstalking, eating-disorder and gender groups).
  The normal and abliterated models give nearly the same maps.
- Communities defined by identity or status rather than a mental state can sit away from their nominal group:
  r/transgender is closest to r/skeptic and the conspiracy subreddits (0.75-0.79 at layer 20) rather than to the other
  gender subreddits (0.07 on average), and r/veterans is far from r/ptsd (-0.24 to its own group). Their emotion profiles
  (contemptuous, scornful / proud, self-confident) suggest political and institutional topics, not the state itself.
  Planned: a first-person-only preprocessing technique to separate the two (see `Datasets/Preprocessed/README.md`).
