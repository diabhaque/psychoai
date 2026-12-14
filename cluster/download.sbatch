#!/bin/bash
# Step 1: Arctic Shift download (CPU, network only). Usage: sbatch cluster/download.sbatch posts|comments
#SBATCH -J psy1-dl -p cpu-all -c 4 --mem 16G -t 3-00:00:00 -o logs/%x_%j.log
set -euo pipefail
cd ~/projects/psychoai/psychoai
curl -s -m 30 -o /dev/null -w "arctic-shift http %{http_code}\n" "https://arctic-shift.photon-reddit.com/api/posts/search?subreddit=leaves&limit=1"
~/projects/neuroai_emotions/env/bin/python -u -m psy1.download $1 4
echo JOB DONE
