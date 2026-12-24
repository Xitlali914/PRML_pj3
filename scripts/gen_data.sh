#!/usr/bin/env bash
# Generate and validate all training/dev/test splits plus the independent
# self-test split on a short CPU Slurm allocation.
set -euo pipefail

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
source "${REPO}/scripts/env.sh"

RUN_CMD="cd '${REPO}' && '${PY}' -m code.data.generate_all && '${PY}' -m code.data.generate_selftest"

if [ -n "${SLURM_JOB_ID:-}" ] || ! command -v srun >/dev/null 2>&1; then
  bash -lc "${RUN_CMD}"
else
  srun -p "${PARTITION:-debug}" -c 4 -t "${TIME_LIMIT:-15}" bash -lc "${RUN_CMD}"
fi
