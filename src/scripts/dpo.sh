#!/usr/bin/env bash
#SBATCH --job-name=prml-dpo
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/dpo-%j.log

set -euo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
source "${REPO}/src/scripts/env.sh"

PREFERENCES="${DPO_PREFERENCES:-src/datasets/dpo/preferences.jsonl}"

if [ ! -f "${PREFERENCES}" ]; then
  "$PY" -m src.train.dpo collect \
    --base-model "${BASE_MODEL}" \
    --policy-adapter model/sft/adapter \
    --instances-dir src/datasets/instances \
    --instances-per-bucket 50 \
    --group-size 8 \
    --output "${PREFERENCES}" \
    --seed 4321 \
    --device cuda
fi

"$PY" -m src.train.dpo train \
  --base-model "${BASE_MODEL}" \
  --sft-adapter model/sft/adapter \
  --preferences "${PREFERENCES}" \
  --dev-instances src/datasets/instances/dev.jsonl \
  --output-dir model/dpo \
  --epochs 1 \
  --lr 5e-6 \
  --beta 0.1 \
  --batch-size 1 \
  --grad-accum 1 \
  --seed 4321 \
  --device cuda \
  "$@"
