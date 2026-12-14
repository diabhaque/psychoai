#!/bin/bash
# Download models (pinned revisions) into the project HF cache. Usage: sbatch cluster/get_models.sbatch [keys...]
# Retries with a read timeout (a stalled shard resumes).
#SBATCH -J psy1-models -p gpu-all --gres=gpu:1 -c 4 --mem 16G -t 12:00:00 -o logs/%x_%j.log
set -euo pipefail
cd ~/projects/psychoai/psychoai && export HF_HOME=~/projects/psychoai/hf HF_HUB_DOWNLOAD_TIMEOUT=60 HF_HUB_DISABLE_PROGRESS_BARS=1
KEYS="$*" ~/projects/neuroai_emotions/env_vl/bin/python -u - <<'PY'
import os, time
from huggingface_hub import snapshot_download
from psy1.config import MODELS
keys = os.environ.get("KEYS", "").split() or list(MODELS)
for k in keys:
    name, rev = MODELS[k]
    for attempt in range(30):
        try:
            p = snapshot_download(name, revision=rev, max_workers=2,
                                  allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*"])
            print(k, "ok", p, flush=True); break
        except Exception as e:
            print(k, "attempt", attempt, "failed:", repr(e)[:200], flush=True); time.sleep(20)
    else:
        raise SystemExit(f"{k}: download failed")
PY
echo JOB DONE
