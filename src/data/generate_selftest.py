"""Generate an independent self-test split disjoint from ``src/datasets/instances/test.jsonl``.

TextWorldExpress defines valid ``test`` fold seeds in ``20000..20999``.
The sealed ``src/datasets/instances/test.jsonl`` uses 100 Sorting seeds (evenly spaced
across ``20000..20999``) and 100 Map Reader instances (drawn from seeds
``20000..20199``). This generator builds a separate canonical JSONL file in
``src/datasets/selftest/test_alt.jsonl`` from unused ``test``-fold instances so users
and TAs can validate the 4-model evaluation pipeline without touching the
checksum-locked ``src/datasets/instances/test.jsonl``.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.generate_instances import (  # noqa: E402
    MAP_PARAMS,
    TEST_MAP_QUOTAS,
    TEST_SORT_QUOTAS,
    _mapreader_record,
    _sorted,
    _sorting_record,
    collect_sorting,
    params_string,
    select_even,
)
from src.data.io_utils import read_jsonl, write_json, write_jsonl  # noqa: E402
from src.env.twx import TWX_VERSION, TWXEnv, verify_jar  # noqa: E402
from src.paths import INSTANCES, SELFTEST_DATA  # noqa: E402


def _excluded_keys(sealed_test_path: Path, env: TWXEnv) -> set[tuple[str, str, int]]:
    """Return ``(game, params, seed)`` keys reserved by the primary test split."""
    if sealed_test_path.is_file():
        return {
            (row["game"], row.get("params", ""), int(row["seed"]))
            for row in read_jsonl(sealed_test_path)
        }
    # Reconstruct the exact Sorting test seeds selected by generate_instances.py
    # even when generate_selftest.py is run before generate_all.py.
    sorting_all = collect_sorting(env, "test", range(20000, 21000))
    reserved: set[tuple[str, str, int]] = set()
    for size, quota in TEST_SORT_QUOTAS.items():
        for row in select_even(sorting_all[size], quota, f"reserved sorting size={size}"):
            reserved.add(("sorting", "", int(row["seed"])))
    return reserved


def build(
    output_path: Path = SELFTEST_DATA / "test_alt.jsonl",
    per_bucket: int = 20,
    sealed_test_path: Path = INSTANCES / "test.jsonl",
) -> dict:
    if per_bucket < 1:
        raise ValueError("per_bucket must be at least 1")

    env = TWXEnv()
    try:
        excluded = _excluded_keys(sealed_test_path, env)

        sorting_candidates = collect_sorting(env, "test", range(20000, 21000))
        selected_rows: list[dict] = []
        for size in sorted(TEST_SORT_QUOTAS):
            available = [
                row
                for row in sorting_candidates[size]
                if ("sorting", "", int(row["seed"])) not in excluded
            ]
            selected_rows.extend(
                select_even(available, per_bucket, f"selftest sorting size={size}")
            )

        # Primary test.jsonl scans 20000..20199 for Map Reader; scanning
        # 20200..20399 stays inside valid test seeds (20000..20999) and is
        # completely disjoint from test.jsonl.
        map_buckets: dict[int, list[dict]] = {1: [], 2: [], 3: []}
        for index, (num_locations, max_distance, distractors) in enumerate(MAP_PARAMS):
            params = params_string(num_locations, max_distance, distractors)
            for seed in range(20200, 20400):
                if ("mapreader", params, seed) in excluded:
                    continue
                record = _mapreader_record(env, "test", index, seed, params)
                distance = record["difficulty"]["distance"]
                if distance in map_buckets:
                    map_buckets[distance].append(record)

        for distance in sorted(TEST_MAP_QUOTAS):
            selected_rows.extend(
                select_even(
                    map_buckets[distance],
                    per_bucket,
                    f"selftest mapreader d={distance}",
                )
            )
    finally:
        env.close()

    selected_rows = _sorted(selected_rows)
    overlap = [
        row["id"]
        for row in selected_rows
        if (row["game"], row.get("params", ""), int(row["seed"])) in excluded
    ]
    if overlap:
        raise RuntimeError(f"self-test split overlaps primary test split: {overlap[:5]}")

    write_jsonl(output_path, selected_rows)

    sorting_counts = Counter(
        str(row["difficulty"]["size"])
        for row in selected_rows
        if row["game"] == "sorting"
    )
    map_counts = Counter(
        str(row["difficulty"]["distance"])
        for row in selected_rows
        if row["game"] == "mapreader"
    )
    meta = {
        "env": {
            "package": "textworld_express",
            "version": TWX_VERSION,
            "jar_sha256": verify_jar(),
        },
        "output": str(output_path),
        "total": len(selected_rows),
        "per_bucket": per_bucket,
        "disjoint_from": str(sealed_test_path),
        "sorting_by_size": dict(sorted(sorting_counts.items())),
        "mapreader_by_distance": dict(sorted(map_counts.items())),
    }
    write_json(output_path.with_suffix(".meta.json"), meta)
    return meta


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=SELFTEST_DATA / "test_alt.jsonl",
        help="output path for the alternative canonical JSONL test set",
    )
    parser.add_argument(
        "--per-bucket",
        type=int,
        default=20,
        help="instances per difficulty bucket (6 buckets total; default 20 -> 120 rows)",
    )
    args = parser.parse_args(argv)
    meta = build(output_path=args.output, per_bucket=args.per_bucket)
    print(f"[selftest] wrote {meta['total']} instances to {args.output}")
    print(
        f"[selftest] sorting={meta['sorting_by_size']} "
        f"mapreader={meta['mapreader_by_distance']}"
    )


if __name__ == "__main__":
    main()
