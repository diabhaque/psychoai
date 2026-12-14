# Datasets

Data files live on Google Drive or on the cluster, not in git. `manifest.json` lists every dataset; get one with

```bash
python scripts/get_data.py --list
python scripts/get_data.py <name>
```

| Name | Folder | What it is | Where |
|---|---|---|---|
| `reddit_raw` | Raw/reddit | Arctic Shift downloads (posts and comments) for every subreddit | cluster |
| `genetics_raw` | Raw/genetics | Supplementary tables of the PGC 2025 and Grotzinger 2022 papers | Drive |
| (external) | Raw/psydefconv | PsyDefConv (help-seeker utterances coded for DMRS defence level) | ask maintainer |
| `reddit_v1` | Preprocessed/reddit_v1 | Sampled texts used for every vector: ≤ 2,000 per subreddit and kind, ≤ 5 per author | cluster |
| `qwen_states_v1` | Preprocessed/qwen_states_v1 | Hidden states per text (layers 8, 12, 16, 20, 24) | cluster |
| `concept_vectors_v1` | Preprocessed/concept_vectors_v1 | One vector per subreddit, per model, text kind and layer | Drive |
| `genetic_rg` | Preprocessed/genetic_rg | Genetic correlations between psychiatric disorders, one row per pair | Drive |
| `defenses_v2` | Preprocessed/defenses_v2 | Synthetic texts for 27 defence mechanisms and 4 styles | cluster |
| `psydef` | Preprocessed/psydef | PsyDefConv utterances in the pipeline's text format | Drive |

How they connect:

```
Raw/reddit ──prepare──> reddit_v1 ──extract (GPU)──> qwen_states_v1 ──maps / extvec──> concept_vectors_v1 ──> Experiments
Raw/genetics ──(by hand from the supplements)──> genetic_rg ──────────────────────────────────────────────────> Experiments
```

A new way of preparing the data (for example keeping only first-person posts) is a new folder in `Preprocessed/`
with its own README; see `CLAUDE.md`.
