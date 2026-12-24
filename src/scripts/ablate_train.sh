#!/usr/bin/env bash
#SBATCH --job-name=prml-ablation
#SBATCH --gres=gpu:1
#SBATCH --time=16:00:00
#SBATCH --output=logs/ablation-%j.log

set -euo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
source "${REPO}/src/scripts/env.sh"
export PYTHONUNBUFFERED=1

"$PY" -m src.train.ablate --base-model "${BASE_MODEL}" "$@"
