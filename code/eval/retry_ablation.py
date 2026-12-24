"""Matched retry ablation on dev, loading each model only once."""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path
from collections import Counter

from code.data.io_utils import read_jsonl, write_json, write_jsonl
from code.eval.evaluate import evaluate
from code.train.model import load_eval_model, set_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["sft", "grpo"])
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if not args.run_id.replace("-", "").replace("_", "").isalnum():
        parser.error("invalid run-id")
    root = Path(__file__).resolve().parents[2]
    out = root / "results/ablations" / args.run_id / args.stage
    out.mkdir(parents=True, exist_ok=False)
    source = root / "data/instances/dev.jsonl"
    instances = read_jsonl(source)
    assert len(instances) == 200
    assert Counter(r["game"] for r in instances) == {"sorting": 100, "mapreader": 100}
    assert all(r["fold"] == "dev" for r in instances)
    model_dir = root / "model" / args.stage / "merged"
    manifest = {
        "stage": args.stage, "model_dir": str(model_dir),
        "model_files": {p.name: {"bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
                        for p in model_dir.iterdir() if p.is_file()},
        "dev_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "seed": 1234, "max_actions": 10, "greedy": True,
        "model_selection": json.loads((model_dir.parent / "result.json").read_text()),
    }
    write_json(out / "manifest.json", manifest)
    set_seed(1234)
    model, tokenizer = load_eval_model(model_dir, device="cuda")
    for variant, allow_retry in [("baseline", True), ("no_retry", False)]:
        set_seed(1234)
        start = time.monotonic()
        rows, metrics = evaluate(model, tokenizer, instances, allow_retry=allow_retry)
        assert len(rows) == 200
        assert all(0 < r["steps"] <= 10 for r in rows)
        if not allow_retry:
            assert all(r["retries"] == 0 for r in rows)
        write_jsonl(out / f"{variant}.jsonl", rows)
        write_json(out / f"{variant}.metrics.json", metrics)
        print(json.dumps(dict(stage=args.stage, variant=variant,
             elapsed_seconds=time.monotonic() - start, metrics=metrics)), flush=True)


if __name__ == "__main__":
    main()

