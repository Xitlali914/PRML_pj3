#!/usr/bin/env bash
#SBATCH --job-name=prml-sft
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/sft-%j.log

set -euo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
source "${REPO}/src/scripts/env.sh"

"$PY" -m src.train.sft \
  --base-model "${BASE_MODEL}" \
  --output-dir model/sft \
  "$@"
