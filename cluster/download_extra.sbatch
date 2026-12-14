#!/bin/bash
# Experiment C: download posts and comments for config.EXTRA only (CPU, network).
#SBATCH -J psy1-dlx -p cpu-all -c 4 --mem 16G -t 1-00:00:00 -o logs/%x_%j.log
set -euo pipefail
cd ~/projects/psychoai/psychoai
for K in posts comments; do ~/projects/neuroai_emotions/env/bin/python -u -m psy1.download $K 4 --extra; done
echo JOB DONE
