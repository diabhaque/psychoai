# Experiments

One folder per experiment: `README.md` (question, data, how to run, findings) and `Results/`. To start a new one,
copy `_template/` and fill in its README before writing code. Put the code in `psy1/<name>.py` and write outputs with
`psy1.config.results("<name>")`.

| Folder | Code | Runs on |
|---|---|---|
| [subreddit_maps](subreddit_maps/) | `psy1.maps`, `psy1.ordered` | vectors: laptop (redraw); new vectors: cluster |
| [emotions171](emotions171/) | `psy1.emotions` | laptop (redraw); needs the 171 emotion vectors for a rerun |
| [steering](steering/) | `psy1.steer`, `psy1.steer_eval` | cluster |
| [defenses](defenses/) | `psy1.defenses`, `psy1.defvec`, `psy1.ordered` | cluster (texts, states), laptop (redraw) |
| [genetics_taxonomy](genetics_taxonomy/) | `psy1.taxonomy`, `psy1.taxplots`, `psy1.layerwise` | laptop (all-layer curve: cluster) |
| [taxonomy_structure](taxonomy_structure/) | `psy1.structure` | laptop; Part B (first-person data) cluster |
| [compositionality](compositionality/) | `psy1.compose` | laptop; Part B (steering) cluster |
