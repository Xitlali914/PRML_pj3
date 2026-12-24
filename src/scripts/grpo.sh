#!/usr/bin/env bash
#SBATCH --job-name=prml-grpo
#SBATCH --gres=gpu:1
#SBATCH --time=16:00:00
#SBATCH --output=logs/grpo-%j.log

set -euo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
source "${REPO}/src/scripts/env.sh"

ARGS=(
  --base-model "${BASE_MODEL}"
  --instances-dir src/datasets/instances
  --output-dir model/grpo
)

if [ -d model/grpo/latest ]; then
  echo "[grpo] resuming from model/grpo/latest"
  ARGS+=(--resume-dir model/grpo/latest)
else
  ARGS+=(--sft-adapter model/sft/adapter)
fi

"$PY" -m src.train.grpo "${ARGS[@]}" "$@"
