# emotions171: projecting communities onto 171 emotion vectors

**Status:** done (Nov 2026)

## Question
Do the communities separate mainly by affect? Which emotions does each community's concept vector point to?

## Data
`concept_vectors_v1/qwen_vl/<kind>/vectors_L20.npz` (Qwen2.5-VL-7B, the model the emotion vectors were made in) and
the 171 emotion vectors from the earlier emotion project (`psy1/config.py` `EMO171`, on the cluster; not on Drive).

## Method
Cosine of each subreddit vector with each emotion vector. Null: cosines of the emotion vectors with 10,000 random
directions; |cos| above its 99.9th percentile (0.055) counts as above chance.

## How to run
```bash
python -m psy1.emotions both 20 --from-csv     # redraw the heatmap from Results/both/cos_L20.csv
python -m psy1.emotions both 20                # full rerun (needs the emotion vectors file)
```

## Results
`Results/<kind>/cos_L20.csv` (subreddits x 171), `top_L20.txt` (top and bottom emotions per subreddit and group),
`heatmap_L20.png`.

## Findings
Profiles are specific and readable: gangstalking points to vengeful, vigilant, vindictive, paranoid; eating disorders to
self-critical, anxious, overwhelmed, ashamed; BPD / self-harm to remorseful, ashamed, guilty, dependent. Mean |cos| is
0.13, well above the random-direction threshold.
