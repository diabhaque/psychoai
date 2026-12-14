# concept_vectors_v1: one vector per subreddit

Concept vector of a subreddit = mean hidden state of its texts minus the mean of all subreddit means (each subreddit
counts once). Subreddits with fewer than 200 texts of the kind used are left out.

Layout: `<model>/<kind>/vectors_L<layer>.npz` and `vectors_ext_L<layer>.npz`
- model: `qwen` (Qwen2.5-7B-Instruct), `qwen_abl` (abliterated version), `qwen_vl` (Qwen2.5-VL-7B, for the emotions)
- kind: `posts`, `comments`, `both`
- layer: 12, 20, 24 (20 is the default map layer)
- `vectors_ext`: the 68 original subreddits plus the 7 extra ones, centred on the ORIGINAL grand mean so the original
  vectors are unchanged (made by `psy1.extvec`).
- `<model>/layer_cos.npz` (when present): cosine matrices of the genetics subreddits at all 29 layers (`psy1.layerwise`).

Fields in each npz: `subs`, `group`, `role`, `vectors` (raw), `unit` (unit length), `n` (texts used), `layer`, `kind`,
`model`. Load with:

```python
import numpy as np
z = np.load("Datasets/Preprocessed/concept_vectors_v1/qwen/both/vectors_ext_L20.npz")
subs, U = list(z["subs"]), z["unit"]          # cosine between subreddits: U @ U.T
```
