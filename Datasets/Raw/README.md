# Raw data

Data exactly as obtained. Never edited in place; anything derived goes to `../Preprocessed/<technique>/`.

- `reddit/`: Arctic Shift API downloads (`python -m psy1.download posts|comments`), one `<sub>.jsonl` (posts) and
  `<sub>.comments.jsonl` per subreddit, newest first, up to 8,000 usable texts each. Cluster only.
- `genetics/`: supplementary tables of Grotzinger et al. 2025 (Nature, doi:10.1038/s41586-025-09820-3, MOESM3) and
  Grotzinger et al. 2022 (Nature Genetics, doi:10.1038/s41588-022-01057-4, MOESM4).
- `psydefconv/`: `PsyDefConv.json`, the PsyDefConv dataset (utterances with DMRS defence levels coded by humans).
