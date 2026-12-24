#!/usr/bin/env bash
#SBATCH --job-name=prml-eval-4models
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/eval-models-%j.log
#
# Evaluate all four models (Base, SFT, GRPO, DPO) on a test set, print the 4x2
# accuracy matrix, and write per-example detailed results.
#
# Usage examples:
#   # From the login/dev container (allocates 1 GPU interactively via srun):
#   bash src/scripts/eval_models.sh --instances /path/to/ta_test.jsonl --output results/ta_eval_details.jsonl
#
#   # As a background Slurm batch job:
#   sbatch src/scripts/eval_models.sh --instances /path/to/ta_test.jsonl --output results/ta_eval_details.jsonl
#
#   # Using the generated independent self-test split:
#   bash src/scripts/eval_models.sh --instances src/datasets/selftest/test_alt.jsonl --output results/selftest_details.jsonl

set -euo pipefail

REPO="${REPO:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
source "${REPO}/src/scripts/env.sh"

if [ -n "${SLURM_JOB_ID:-}" ] || ! command -v srun >/dev/null 2>&1; then
  "$PY" -m src.eval.benchmark --base-model "${BASE_MODEL}" "$@"
else
  srun -p "${PARTITION:-debug}" --gres=gpu:1 -t "${TIME_LIMIT:-60}" \
    "$PY" -m src.eval.benchmark --base-model "${BASE_MODEL}" "$@"
fi
