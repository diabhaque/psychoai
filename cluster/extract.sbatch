#!/bin/bash
# Steps 2-3 for one model: states per text (one H200), then concept vectors and t-SNE maps.
# Usage: sbatch cluster/extract.sbatch qwen|qwen_abl
#SBATCH -J psy1-x -p gpu-H200 -A h200_collaborator -q h200_collaborator_qos --gres=gpu:1 -c 8 --mem 128G -t 1-00:00:00 -o logs/%x_%j.log
set -euo pipefail
cd ~/projects/psychoai/psychoai && export HF_HOME=~/projects/psychoai/hf HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
[ -s Datasets/Preprocessed/qwen_states_v1/states_$1.npz ] || ~/projects/neuroai_emotions/env_vl/bin/python -u -m psy1.extract $1
export PYTHONPATH=$PWD/pkgs; for K in posts comments both; do for L in 12 20 24; do ~/projects/neuroai_emotions/env/bin/python -u -m psy1.maps $1 $K $L; done; done
echo JOB DONE
