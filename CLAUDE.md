# Instructions for AI assistants (Claude, ChatGPT, Codex, ...)

Read this before changing anything. The people asking are mostly psychologists, not programmers: explain what you
did in plain language, show results as plots or small tables, and say clearly what a number does and does not show.

## What the project is

Concept vectors for mental states. Text from Reddit communities is fed to Qwen2.5-7B-Instruct; the mean residual-stream
activation of a community's texts, minus the mean over all communities, is that community's concept vector. Experiments
compare the geometry of these vectors with psychiatric taxonomies (DSM-5-TR, HiTOP), genetic correlations, emotion
vectors, and defence mechanisms. See README.md for the folder map and the experiments so far.

## Layout rules

- **Datasets/Raw/<source>/**: data exactly as obtained. Never edit in place.
- **Datasets/Preprocessed/<technique>/**: every new way of preparing data gets a NEW folder (e.g. `reddit_firstperson_v1`)
  with a README.md: input, every step and parameter, the code that made it, row counts. Never overwrite an existing
  technique's files; make `_v2`.
- **Experiments/<name>/**: README.md (copy `Experiments/_template/README.md`) + `Results/`. Code for an experiment
  goes in `psy1/<name>.py` (run as `python -m psy1.<name>`) or, for a quick one, `Experiments/<name>/run.py`.
  Write outputs only with `psy1.config.results("<name>", ...)`, which returns `Experiments/<name>/Results/...`.
- All paths come from `psy1/config.py` (`RAW`, `PRE`, `DATA`, `STATES`, `VECTORS`, `GENETICS`, `results()`). Do not
  hard-code paths.
- Update the experiment's README "Findings" section and the table in the top README.md when results change.

## Data rules (important)

- **Never commit data files** (anything under Datasets/ except README.md, manifest.json and the small SUBREDDITS.md /
  prepare_counts.json). `.gitignore` enforces this; do not force-add.
- **Never quote real Reddit posts or usernames** in READMEs, results, plots, commit messages or anything that leaves
  the machine. Aggregates, counts and paraphrased descriptions are fine.
- **Condition and community vectors come from real text only.** Synthetic (LLM-written) text is allowed only for
  defence / style constructs (as in `defenses_v2`), never to stand in for a condition.
- New datasets: add an entry to `Datasets/manifest.json`; uploads to Drive are done by the data owner with
  `scripts/pack_data.py`.

## Statistics rules

- Pairs of subreddits are not independent: test similarity matrices with permutation of labels (Mantel / QAP), as in
  `psy1/taxonomy.py`, not with ordinary correlation p-values.
- Do not choose analysis settings (layer, subreddit mapping, filtering) by which gives the best match to the outcome
  you are testing. Fix them in advance or report every setting (see `genetics_results.csv`).
- Report effect sizes and the number of items, not only p-values. Say when n is small.

## Running things

- Laptop: `pip install -r requirements.txt`, `python scripts/get_data.py <name>`, then `python -m psy1.<module>`.
  Each module's docstring says what it reads and writes.
- GPU steps (hidden states, steering, text generation) run on the QCRI cluster via `cluster/*.sbatch`. If a request
  needs them, write the job script and tell the user; do not try to run 7B models on a laptop.
- Cluster etiquette: no heavy work on the login node (run Slurm jobs), never copy large files over the VPN, never
  print or store passwords or tokens.

## Style

Keep code short and plain (numpy / scipy / matplotlib), one module per step, a docstring at the top saying what it
does, its inputs and outputs, and how to run it. Prefer changing an existing module's options over copying it.
