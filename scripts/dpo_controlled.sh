#!/usr/bin/env bash
#SBATCH --job-name=prml-dpo-control
#SBATCH --chdir=/home/g19/PRML_pj3
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=/home/g19/PRML_pj3/logs/dpo-control-%j.log

set -euo pipefail
source "$HOME/PRML_pj3/scripts/env.sh"

mkdir -p data/dpo runs/dpo_control_v3

"$PY" -m code.eval.evaluate \
  --model-dir model/sft/adapter \
  --base-model model/Qwen3-4B \
  --instances data/instances/dev.jsonl \
  --output runs/dpo_control_v3/sft_contextual.jsonl \
  --metrics runs/dpo_control_v3/sft_contextual.metrics.json \
  --device cuda \
  --observation-context contextual

"$PY" -m code.train.dpo collect \
  --base-model model/Qwen3-4B \
  --policy-adapter model/sft/adapter \
  --instances-dir data/instances \
  --instances-per-bucket 50 \
  --group-size 8 \
  --max-actions 10 \
  --output data/dpo/preferences_v3.jsonl \
  --progress-weight 0.5 \
  --invalid-weight 0.05 \
  --seed 4321 \
  --device cuda

"$PY" -m code.train.dpo train \
  --base-model model/Qwen3-4B \
  --sft-adapter model/sft/adapter \
  --preferences data/dpo/preferences_v3.jsonl \
  --dev-instances data/instances/dev.jsonl \
  --output-dir runs/dpo_control_v3/dpo \
  --epochs 1 \
  --lr 5e-6 \
  --beta 0.1 \
  --batch-size 1 \
  --grad-accum 1 \
  --seed 4321 \
  --device cuda
