# qwen_states_v1: hidden states per text

Made by `python -m psy1.extract <model>` on the cluster (`cluster/extract.sbatch`). For each text: plain text (no chat
template), up to 512 tokens, bf16; the residual-stream state averaged over tokens 5 to the end, saved at hidden-state
indices 8, 12, 16, 20, 24 (0 = embeddings, 28 = last) as fp16.

Files: `states_<model>.npz` (ids, subreddit, kind, token counts, model and revision) and `states_<model>_h.npy`
([texts, 5, 3584]); `_extra_`, `_defenses_v2_`, `_psydef_` variants for the other text sets; `layer_sums_<model>.npz`
(per-subreddit sums at all 29 layers, from `psy1.layerwise`). Models and pinned revisions: `psy1/config.py` `MODELS`.
Too large for Drive; cluster only.
