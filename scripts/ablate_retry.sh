#!/usr/bin/env bash
#SBATCH --job-name=prml-retry
#SBATCH --chdir=/home/g19/PRML_pj3
#SBATCH --gres=gpu:1
#SBATCH --time=00:45:00
#SBATCH --output=/home/g19/PRML_pj3/logs/retry-%j.log
set -euo pipefail
source /home/g19/PRML_pj3/scripts/env.sh
export PYTHONUNBUFFERED=1
"$PY" -m code.eval.retry_ablation "$@"
