#!/usr/bin/env bash
# One-time server environment check: install user-level JRE (jdk4py) and verify
# direct access to the shared Qwen3-4B base model under /shared/models/Qwen3-4B.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
PY="${PY:-$HOME/.venv/bin/python}"
BASE_MODEL="${BASE_MODEL:-/shared/models/Qwen3-4B}"

if ! "$PY" -c "import jdk4py" >/dev/null 2>&1; then
  uv pip install --python "$PY" jdk4py
fi
JAVA="$("$PY" -c 'import pathlib, jdk4py; print(pathlib.Path(jdk4py.JAVA_HOME) / "bin" / "java")')"
test -x "$JAVA"
"$JAVA" -version

if [ ! -f "${BASE_MODEL}/config.json" ]; then
  echo "ERROR: shared base model not found at ${BASE_MODEL}/config.json" >&2
  exit 1
fi
echo "[setup] verified shared base model: ${BASE_MODEL}"
mkdir -p "${REPO}/logs" "${REPO}/results" "${REPO}/model"
