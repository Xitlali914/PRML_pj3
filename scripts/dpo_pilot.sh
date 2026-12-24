#!/usr/bin/env bash
#SBATCH --job-name=prml-dpo-pilot
#SBATCH --chdir=/home/g19/PRML_pj3
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=/home/g19/PRML_pj3/logs/dpo-pilot-%j.log

set -euo pipefail
source "$HOME/PRML_pj3/scripts/env.sh"

mkdir -p data/dpo

"$PY" -m code.train.dpo collect \
  --base-model model/Qwen3-4B \
  --policy-adapter model/sft/adapter \
  --instances-dir data/instances \
  --instances-per-bucket 20 \
  --group-size 8 \
  --max-actions 10 \
  --output data/dpo/pilot_preferences_v2.jsonl \
  --progress-weight 0.5 \
  --invalid-weight 0.05 \
  --seed 1234 \
  --device cuda

"$PY" -m code.train.dpo train \
  --base-model model/Qwen3-4B \
  --sft-adapter model/sft/adapter \
  --preferences data/dpo/pilot_preferences_v2.jsonl \
  --dev-instances data/instances/dev.jsonl \
  --output-dir runs/dpo_pilot_v2 \
  --epochs 1 \
  --lr 5e-6 \
  --beta 0.1 \
  --batch-size 1 \
  --grad-accum 8 \
  --seed 1234 \
  --device cuda
