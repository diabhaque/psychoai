#!/bin/bash
# Step 3 only (CPU): concept vectors and all maps for both models, from the saved states.
#SBATCH -J psy1-maps -p cpu-all -c 8 --mem 64G -t 06:00:00 -o logs/%x_%j.log
set -euo pipefail
cd ~/projects/psychoai/psychoai
PY=~/projects/neuroai_emotions/env/bin/python
[ -d pkgs/adjustText ] || $PY -m pip install -q --target pkgs adjustText --no-deps
export PYTHONPATH=$PWD/pkgs
for M in qwen qwen_abl; do for K in posts comments both; do for L in 12 20 24; do $PY -u -m psy1.maps $M $K $L; done; done; done
echo JOB DONE
