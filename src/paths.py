"""Central path configuration for PRML Project 3.

Every entry point resolves paths through this module so that moving the
repository (or overriding weight locations) only requires changing one place or
passing the documented CLI flags.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THIRD_PARTY = ROOT / "src" / "third_party"
DATA = ROOT / "src" / "datasets"
MODEL = ROOT / "model"
RESULTS = ROOT / "results"

INSTANCES = DATA / "instances"
SFT = DATA / "sft"
DPO_DATA = DATA / "dpo"
SELFTEST_DATA = DATA / "selftest"

SHARED_BASE_MODEL_DIR = Path(
    os.environ.get("BASE_MODEL", "/shared/models/Qwen3-4B")
)
LOCAL_BASE_MODEL_DIR = MODEL / "Qwen3-4B"
BASE_MODEL_DIR = (
    SHARED_BASE_MODEL_DIR
    if SHARED_BASE_MODEL_DIR.is_dir()
    else LOCAL_BASE_MODEL_DIR
)

SFT_DIR = MODEL / "sft"
GRPO_DIR = MODEL / "grpo"
DPO_DIR = MODEL / "dpo"


def ensure_output_dirs() -> None:
    for path in (DATA, INSTANCES, SFT, DPO_DATA, SELFTEST_DATA, MODEL, RESULTS):
        path.mkdir(parents=True, exist_ok=True)
