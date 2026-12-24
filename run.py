#!/usr/bin/env python
"""Run the frozen agent on the project's canonical instance JSONL format.

Course-specific input adapters can map their records to this schema while
keeping the same episode loop, action budget, model loading and output format.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def main(argv: list[str] | None = None) -> int:
    """Execute the shared evaluator for canonical project instances."""
    command = list(sys.argv[1:] if argv is None else argv)
    from code.eval.evaluate import main as evaluate_main

    evaluate_main(command)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
