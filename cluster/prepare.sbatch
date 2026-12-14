#!/bin/bash
# Step 1b: sample posts and comments -> Datasets/Preprocessed/reddit_v1/posts.jsonl
#SBATCH -J psy1-prep -p cpu-all -c 2 --mem 48G -t 04:00:00 -o logs/%x_%j.log
set -euo pipefail
cd ~/projects/psychoai/psychoai
~/projects/neuroai_emotions/env/bin/python -u -m psy1.prepare
echo JOB DONE
