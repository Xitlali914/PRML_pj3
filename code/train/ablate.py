"""Isolated GRPO ablation commands. Never requests GPUs itself."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

VARIANTS = {
    "baseline": [],
    "no_progress": ["--progress-weight", "0"],
    "no_invalid_penalty": ["--invalid-weight", "0"],
    "no_kl": ["--kl", "0"],
    "no_curriculum": ["--no-curriculum"],
    "g4": ["--group-size", "4"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("--run-id", default="seed1234")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.run_id.replace("-", "").replace("_", "").isalnum():
        parser.error("run-id must contain letters, digits, hyphens or underscores")
    root = Path(__file__).resolve().parents[2]
    output = root / "model/ablations" / args.run_id / args.variant
    results = root / "results/ablations" / args.run_id / args.variant
    command = [
        sys.executable, "-m", "code.train.grpo",
        "--base-model", str(root / "model/Qwen3-4B"),
        "--sft-adapter", str(root / "model/sft/adapter"),
        "--instances-dir", str(root / "data/instances"),
        "--dev-instances", str(root / "data/instances/dev.jsonl"),
        "--output-dir", str(output), "--results-dir", str(results),
        "--updates", "300", "--eval-every", "25", "--seed", "1234",
        *VARIANTS[args.variant],
    ]
    print(json.dumps(command, ensure_ascii=False), flush=True)
    if args.dry_run:
        return
    if output.exists() or results.exists():
        parser.error("output exists; choose a fresh run-id")
    output.mkdir(parents=True)
    (output / "source_commit.txt").write_bytes(
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root)
    )
    (output / "source.patch").write_bytes(subprocess.check_output(["git", "diff"], cwd=root))
    subprocess.run(command, cwd=root, check=True)


if __name__ == "__main__":
    main()
