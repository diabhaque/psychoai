#!/bin/bash
# Experiment C: download + sample config.EXTRA on gpu-all (no GPU work; used when cpu-all nodes are down).
#SBATCH -J psy1-dlxg -p gpu-all --gres=gpu:1 -c 4 --mem 16G -t 1-00:00:00 -o logs/%x_%j.log
set -euo pipefail
cd ~/projects/psychoai/psychoai
for K in posts comments; do ~/projects/neuroai_emotions/env/bin/python -u -m psy1.download $K 4 --extra; done
~/projects/neuroai_emotions/env/bin/python -u -m psy1.prepare --extra
echo JOB DONE
