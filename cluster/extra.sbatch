#!/bin/bash
# Experiment C extra subreddits (config.EXTRA): sample -> states (qwen, qwen_abl) -> vectors on the original centring.
# Run after: sbatch cluster/download_extra.sbatch. Usage: sbatch --dependency=afterok:<dl> cluster/extra.sbatch
#SBATCH -J psy1-extra -p gpu-H200 -A h200_collaborator -q h200_collaborator_qos --gres=gpu:1 -c 8 --mem 128G -t 06:00:00 -o logs/%x_%j.log
set -euo pipefail
cd ~/projects/psychoai/psychoai && export HF_HOME=~/projects/psychoai/hf HF_HUB_OFFLINE=1
~/projects/neuroai_emotions/env/bin/python -u -m psy1.prepare --extra
for M in qwen qwen_abl; do
  ~/projects/neuroai_emotions/env_vl/bin/python -u -m psy1.extract $M --in Datasets/Preprocessed/reddit_v1/extra.jsonl --tag extra
  PYTHONPATH=$PWD/pkgs ~/projects/neuroai_emotions/env/bin/python -u -m psy1.extvec $M
done
echo JOB DONE
