#!/usr/bin/env bash
#SBATCH --job-name=prml-ablation
#SBATCH --chdir=/home/g19/PRML_pj3
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=/home/g19/PRML_pj3/logs/ablation-%j.log
set -euo pipefail
export REPO=/home/g19/PRML_pj3
source "$REPO/scripts/env.sh"
export PYTHONUNBUFFERED=1
"$PY" -m code.train.ablate "$@"
