#!/bin/bash
# Experiment C extra subreddits (config.EXTRA): sample -> states (qwen, qwen_abl) -> vectors on the original centring.
# A100 copy of extra.sbatch (same steps), for when the H200 queue is long.
#SBATCH -J psy1-extraA -p gpu-A100 -A a100 -q a100_qos --gres=gpu:1 -c 8 --mem 128G -t 06:00:00 -o logs/%x_%j.log
set -euo pipefail
cd ~/projects/psychoai/psychoai && export HF_HOME=~/projects/psychoai/hf HF_HUB_OFFLINE=1
~/projects/neuroai_emotions/env/bin/python -u -m psy1.prepare --extra
for M in qwen qwen_abl; do
  ~/projects/neuroai_emotions/env_vl/bin/python -u -m psy1.extract $M --in Datasets/Preprocessed/reddit_v1/extra.jsonl --tag extra
  PYTHONPATH=$PWD/pkgs ~/projects/neuroai_emotions/env/bin/python -u -m psy1.extvec $M
done
echo JOB DONE
