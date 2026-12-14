#!/bin/bash
# 1e v2: defence/style texts (3 formats, narrator unaware for non-mature defences), selection, states, vectors,
# checks, subreddit projections, PsyDefConv validation (cosine, length-controlled). One H200.
#SBATCH -J psy1-def2 -p gpu-H200 -A h200_collaborator -q h200_collaborator_qos --gres=gpu:1 -c 8 --mem 128G -t 12:00:00 -o logs/%x_%j.log
set -euo pipefail
cd ~/projects/psychoai/psychoai && export HF_HOME=~/projects/psychoai/hf HF_HUB_OFFLINE=1 PYTHONPATH=$PWD/pkgs
E=~/projects/neuroai_emotions
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$E/env_vllm/bin/python -u -m psy1.defenses generate
$E/env/bin/python -u -m psy1.defenses select
[ -s Datasets/Preprocessed/qwen_states_v1/states_defenses_v2_qwen.npz ] || $E/env_vl/bin/python -u -m psy1.extract qwen --in Datasets/Preprocessed/defenses_v2/texts.jsonl --tag defenses_v2
[ -s Datasets/Preprocessed/qwen_states_v1/states_psydef_qwen.npz ] || $E/env_vl/bin/python -u -m psy1.extract qwen --in Datasets/Preprocessed/psydef/texts.jsonl --tag psydef --start 0
for L in 20 12 24; do $E/env/bin/python -u -m psy1.defvec analyze $L; done
echo JOB DONE
