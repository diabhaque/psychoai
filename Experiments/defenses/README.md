# defenses: vectors for defence mechanisms (DMRS) and where communities fall

**Status:** done (v2, Nov 2026)

## Question
Can we build vectors for the 27 DMRS defence mechanisms (and 4 styles), do they respect the DMRS maturity hierarchy,
do they track human coding of real utterances, and which defences do the communities lean on?

## Data
`defenses_v2` (synthetic texts, the only place synthetic text is used), `psydef` (PsyDefConv, human-coded),
`concept_vectors_v1/qwen/both`.

## How to run
Cluster: `sbatch cluster/defenses_v2.sbatch`. Laptop redraw: `python -m psy1.ordered 20`.

## Results
`Results/defenses_v2/`: `report_L*.txt`, `construct_cosine_L*.png`, `subreddits_x_defenses_L*.{csv,png}`,
`subreddits_x_defenses_clustered_L20.png`, `select_report.txt`, `vectors_L*.npz` (the defence vectors).
`Results/defenses/`: v1 (stories only), kept for comparison.

## Findings (layer 20)
- Split-half reliability: median own cosine 0.92; every construct is its own nearest neighbour (31/31).
- The vectors recover the DMRS hierarchy: closer levels are more similar (Spearman -0.37 over 351 pairs, p < 0.001).
- PsyDefConv: a maturity index (level-7 minus levels 1-3 defences) correlates with human-coded level, rho = 0.32
  (p < 0.001), but only 0.06 once utterance length is partialled out; on utterances of 20+ words, rho = 0.29 and 0.21
  length-partialled. Length is a real confound here.
- Communities: gangstalking and conspiracy lean on omnipotence and intellectualization; BPD / self-harm on acting out,
  splitting and self-blame.
