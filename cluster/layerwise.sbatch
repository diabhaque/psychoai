#!/bin/bash
# Experiment C, all layers: per-subreddit mean states at every hidden-state index -> concept_vectors_v1/<key>/layer_cos.npz (small).
# Usage: sbatch cluster/layerwise.sbatch   (then locally: rsync Datasets/Preprocessed/concept_vectors_v1/*/layer_cos.npz; python -m psy1.layerwise plot)
#SBATCH -J psy1-layers -p gpu-A100 -A a100 -q a100_qos --gres=gpu:1 -c 8 --mem 64G -t 12:00:00 -o logs/%x_%j.log
set -euo pipefail
cd ~/projects/psychoai/psychoai && export HF_HOME=~/projects/psychoai/hf HF_HUB_OFFLINE=1
for M in qwen qwen_abl; do
  ~/projects/neuroai_emotions/env_vl/bin/python -u -m psy1.layerwise extract $M
  PYTHONPATH=$PWD/pkgs ~/projects/neuroai_emotions/env/bin/python -u -m psy1.layerwise cos $M
done
echo JOB DONE
