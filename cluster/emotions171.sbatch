#!/bin/bash
# Subreddit states in Qwen2.5-VL-7B (one H200), subreddit vectors (layer 20), projection onto the 171 emotion vectors.
#SBATCH -J psy1-emo171 -p gpu-H200 -A h200_collaborator -q h200_collaborator_qos --gres=gpu:1 -c 8 --mem 128G -t 12:00:00 -o logs/%x_%j.log
set -euo pipefail
cd ~/projects/psychoai/psychoai && export HF_HOME=~/projects/psychoai/hf HF_HUB_OFFLINE=1 PYTHONPATH=$PWD/pkgs
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
[ -s Datasets/Preprocessed/qwen_states_v1/states_qwen_vl.npz ] || ~/projects/neuroai_emotions/env_vl/bin/python -u -m psy1.extract qwen_vl
for K in posts both; do
  ~/projects/neuroai_emotions/env/bin/python -u -m psy1.maps qwen_vl $K 20
  ~/projects/neuroai_emotions/env/bin/python -u -m psy1.emotions $K 20
done
echo JOB DONE
