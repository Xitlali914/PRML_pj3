"""Command-line contract shared by the standalone and course-facing runner."""

from __future__ import annotations

import argparse

from code.env.protocol import MAX_ENV_ACTIONS


def nonnegative_int(value: str) -> int:
    """Parse a count argument that cannot silently slice from the end."""
    try:
        result = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if result < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Greedy evaluation on canonical TextWorldExpress instance JSONL."
    )
    parser.add_argument("--model-dir", required=True)
    parser.add_argument(
        "--base-model", default=None,
        help="base model directory when --model-dir is a LoRA adapter",
    )
    parser.add_argument("--instances", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metrics", default=None)
    parser.add_argument(
        "--max-actions", type=int, default=MAX_ENV_ACTIONS,
        choices=range(1, MAX_ENV_ACTIONS + 1),
        help=f"maximum environment actions per instance, at most {MAX_ENV_ACTIONS}",
    )
    parser.add_argument(
        "--observation-context",
        choices=("contextual", "legacy"),
        default="contextual",
        help="retain public room text when reading maps",
    )
    parser.add_argument(
        "--limit", type=nonnegative_int, default=0,
        help="evaluate at most this many instances, or all instances when zero",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--no-retry", action="store_true")
    parser.add_argument("--no-history", action="store_true")
    return parser
