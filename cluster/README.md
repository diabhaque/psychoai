# Cluster jobs (QCRI Panther, Slurm)

GPU steps: hidden states, steering, synthetic texts. Clone the repo to `~/projects/psychoai/psychoai` on Panther
(the job scripts `cd` there), create `logs/`, and submit from the repo root, e.g. `sbatch cluster/extract.sbatch qwen`.

| Script | Step | Partition |
|---|---|---|
| `download.sbatch posts\|comments` | Arctic Shift download -> `Datasets/Raw/reddit` | cpu-all |
| `download_extra*.sbatch` | the same for `config.EXTRA` (CPU / gpu-all fallback) | cpu-all / gpu-all |
| `prepare.sbatch` | sample texts -> `Datasets/Preprocessed/reddit_v1` | cpu-all |
| `get_models.sbatch [keys]` | download pinned model revisions into `~/projects/psychoai/hf` | gpu-all |
| `extract.sbatch qwen\|qwen_abl` | hidden states + vectors + maps | H200 |
| `extra.sbatch` / `extra_a100.sbatch` | states and vectors for the extra subreddits | H200 / A100 |
| `maps.sbatch` | vectors and maps from saved states | cpu-all |
| `emotions171.sbatch` | Qwen2.5-VL states, vectors, emotion projection | H200 |
| `steer.sbatch qwen\|qwen_abl` | steering + evaluation | H200 |
| `defenses_v2.sbatch` | defence texts, states, vectors, validation | H200 |
| `layerwise.sbatch` | per-subreddit means at all 29 layers | A100 |

Rules: nothing heavy on the login node (it kills long processes), never copy large files over the VPN (bring back
only small results), no passwords or tokens in scripts. Python environments are reused from
`~/projects/neuroai_emotions` (`env_vl`: torch / transformers; `env`: analysis; `env_vllm`: generation).
