"""Launcher for isolated GRPO ablation variants (run inside a GPU allocation)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from code.paths import BASE_MODEL_DIR, INSTANCES, MODEL, RESULTS, SFT_DIR  # noqa: E402

VARIANTS: dict[str, list[str]] = {
    "baseline": [],
    "no_sft": ["--from-base"],
    "no_progress": ["--progress-weight", "0"],
    "no_invalid_penalty": ["--invalid-weight", "0"],
    "no_kl": ["--kl", "0"],
    "no_curriculum": ["--no-curriculum"],
    "g4": ["--group-size", "4"],
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("--base-model", type=Path, default=BASE_MODEL_DIR)
    parser.add_argument("--sft-adapter", type=Path, default=SFT_DIR / "adapter")
    parser.add_argument("--run-id", default="seed1234")
    parser.add_argument("--updates", type=int, default=300)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not args.run_id.replace("-", "").replace("_", "").isalnum():
        parser.error("run-id must contain letters, digits, hyphens or underscores")

    output = MODEL / "ablations" / args.run_id / args.variant
    results = RESULTS / "ablations" / args.run_id / args.variant
    command = [
        sys.executable,
        "-m",
        "code.train.grpo",
        "--base-model",
        str(args.base_model),
        "--instances-dir",
        str(INSTANCES),
        "--dev-instances",
        str(INSTANCES / "dev.jsonl"),
        "--output-dir",
        str(output),
        "--results-dir",
        str(results),
        "--updates",
        str(args.updates),
        "--eval-every",
        str(args.eval_every),
        "--seed",
        str(args.seed),
        *VARIANTS[args.variant],
    ]
    if args.variant != "no_sft":
        command.extend(["--sft-adapter", str(args.sft_adapter)])

    print(json.dumps(command, ensure_ascii=False), flush=True)
    if args.dry_run:
        return
    if output.exists() or results.exists():
        parser.error("output exists; choose a fresh --run-id")
    output.mkdir(parents=True)
    subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
