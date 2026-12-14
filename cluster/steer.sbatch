#!/bin/bash
# Steering with the subreddit concept vectors (one H200), then the independent TF-IDF check (CPU part, same job).
# Usage: sbatch cluster/steer.sbatch qwen|qwen_abl [--smoke]
#SBATCH -J psy1-steer -p gpu-H200 -A h200_collaborator -q h200_collaborator_qos --gres=gpu:1 -c 8 --mem 96G -t 08:00:00 -o logs/%x_%j.log
set -euo pipefail
cd ~/projects/psychoai/psychoai && export HF_HOME=~/projects/psychoai/hf HF_HUB_OFFLINE=1
~/projects/neuroai_emotions/env_vl/bin/python -u -m psy1.steer $1 ${2:-}
[ "${2:-}" = "--smoke" ] || ~/projects/neuroai_emotions/env/bin/python -u -m psy1.steer_eval $1
echo JOB DONE
