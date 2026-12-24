"""TA benchmark runner evaluating Base, SFT, GRPO, and DPO models on a test set.

Features:
  * Evaluates the four required stages sequentially (freeing GPU memory between
    stages so all four fit on a single 24GB GPU):
      1. Base (基模)
      2. SFT 后
      3. GRPO 后
      4. DPO 后
  * Accepts canonical JSONL (or JSON list) test files provided by TAs or
    generated via ``python -m code.data.generate_selftest``.
  * Prints a 4 x 2 overall accuracy matrix to stdout (rows = 4 models,
    columns = Sorting and Map Reader overall accuracy).
  * Writes per-example detailed records (input, prediction, label, is_correct,
    and turn-by-turn traces) to ``--output`` and a structured summary JSON to
    ``<output>.summary.json``.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from code.data.io_utils import write_json, write_jsonl  # noqa: E402
from code.env.prompt import (  # noqa: E402
    MAX_PROMPT_TOKENS,
    parse_action,
    render_prompt,
    repair_prompt,
)
from code.env.protocol import MAX_ENV_ACTIONS, validate_action_limit  # noqa: E402
from code.env.twx import TWXEnv  # noqa: E402
from code.eval.cli import nonnegative_int  # noqa: E402
from code.eval.evaluate import generate_text  # noqa: E402
from code.paths import (  # noqa: E402
    BASE_MODEL_DIR,
    DPO_DIR,
    GRPO_DIR,
    INSTANCES,
    RESULTS,
    SELFTEST_DATA,
    SFT_DIR,
)

MODEL_SPECS: tuple[tuple[str, str], ...] = (
    ("base", "基模 (Base)"),
    ("sft", "SFT 后 (SFT)"),
    ("grpo", "GRPO 后 (GRPO)"),
    ("dpo", "DPO 后 (DPO)"),
)

GAME_COLUMNS: tuple[tuple[str, str], ...] = (
    ("sorting", "Sorting"),
    ("mapreader", "Map Reader"),
)

_NON_ESSENTIAL_PREFIX = ("look around", "task")


def load_test_instances(path: Path) -> list[dict]:
    """Load test instances from canonical JSONL or a JSON array/object."""
    if not path.is_file():
        raise FileNotFoundError(f"test instances file not found: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"test instances file is empty: {path}")

    if text.startswith("[") or (text.startswith("{") and "\n" not in text):
        try:
            payload = json.loads(text)
            if isinstance(payload, list):
                rows = payload
            elif isinstance(payload, dict) and isinstance(payload.get("instances"), list):
                rows = payload["instances"]
            else:
                rows = [payload]
        except json.JSONDecodeError:
            rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]

    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"instance #{index} must be a JSON object")
        if row.get("game") not in {"sorting", "mapreader"}:
            raise ValueError(
                f"instance #{index} has unsupported game {row.get('game')!r}; "
                "expected 'sorting' or 'mapreader'"
            )
        if "seed" not in row:
            raise ValueError(f"instance #{index} is missing required field 'seed'")
    return rows


def resolve_stage_model_dir(path: Path, stage_dir: Path | None = None) -> Path:
    """Resolve a trained stage model directory, preferring merged weights."""
    if path.is_dir():
        if (path / "config.json").is_file() or (path / "adapter_config.json").is_file():
            return path
        if (path / "merged" / "config.json").is_file():
            return path / "merged"
        if (path / "adapter" / "adapter_config.json").is_file():
            return path / "adapter"
    if stage_dir is not None and path == stage_dir / "merged":
        adapter_fallback = stage_dir / "adapter"
        if (adapter_fallback / "adapter_config.json").is_file():
            return adapter_fallback
    return path


def _instance_id(instance: dict, index: int) -> str:
    fold = instance.get("fold", "test")
    if instance.get("id"):
        return str(instance["id"])
    return f"{instance['game']}-{fold}-{int(instance['seed']):06d}-{index:04d}"


def _clean_gold_sequence(game: str, actions: Sequence[str]) -> list[str]:
    cleaned = [str(action) for action in actions if not str(action).startswith("ERROR:")]
    if game == "mapreader":
        while cleaned and cleaned[0] in _NON_ESSENTIAL_PREFIX:
            cleaned.pop(0)
    return cleaned


def collect_reference_labels(instances: Sequence[dict]) -> dict[str, dict]:
    """Build per-instance reference labels strictly outside model evaluation.

    If an input record provides explicit ``label``, ``reference_actions``,
    ``gold_actions``, or ``target_actions``, that value is preserved; otherwise
    TextWorldExpress's built-in gold sequence is queried once before evaluation
    and never exposed to the evaluated models.
    """
    labels: dict[str, dict] = {}
    need_env: list[tuple[str, dict]] = []
    for index, instance in enumerate(instances):
        iid = _instance_id(instance, index)
        explicit = (
            instance.get("label")
            or instance.get("reference_actions")
            or instance.get("gold_actions")
            or instance.get("target_actions")
        )
        if explicit is not None:
            if isinstance(explicit, dict):
                labels[iid] = dict(explicit)
            elif isinstance(explicit, list):
                labels[iid] = {
                    "target_success": True,
                    "target_score": 1.0,
                    "reference_actions": [str(item) for item in explicit],
                }
            else:
                labels[iid] = {
                    "target_success": True,
                    "target_score": 1.0,
                    "reference": explicit,
                }
        else:
            need_env.append((iid, instance))

    if not need_env:
        return labels

    env = TWXEnv()
    try:
        for iid, instance in need_env:
            game = instance["game"]
            params = instance.get("params", "")
            fold = instance.get("fold", "test")
            seed = int(instance["seed"])
            raw_env = getattr(env, "_env", None)
            ref_actions: list[str] = []
            if raw_env is not None and hasattr(raw_env, "load") and hasattr(raw_env, "getGoldActionSequence"):
                raw_env.load(game, params)
                raw_env.reset(seed=seed, gameFold=fold, generateGoldPath=True)
                ref_actions = _clean_gold_sequence(game, raw_env.getGoldActionSequence())
            labels[iid] = {
                "target_success": True,
                "target_score": 1.0,
                "reference_actions": ref_actions,
            }
    finally:
        env.close()
    return labels


def _act_detailed(
    model,
    tokenizer,
    prompt: str,
    valid_actions: list[str],
    device: str,
    max_new_tokens: int = 48,
    allow_retry: bool = True,
) -> dict:
    raw_first = generate_text(
        model, tokenizer, prompt, device, max_new_tokens, do_sample=False
    )
    action, parsed = parse_action(raw_first, valid_actions)
    raw_repair: str | None = None
    retries = 0
    if not parsed and allow_retry:
        retries = 1
        raw_repair = generate_text(
            model,
            tokenizer,
            repair_prompt(prompt, tokenizer),
            device,
            max_new_tokens,
            do_sample=False,
        )
        action, parsed = parse_action(raw_repair, valid_actions)
    return {
        "action": action,
        "parsed": parsed,
        "raw_output": raw_first,
        "repair_output": raw_repair,
        "final_raw_output": raw_repair if raw_repair is not None else raw_first,
        "retries": retries,
    }


def evaluate_stage(
    stage_key: str,
    stage_label: str,
    model_dir: Path,
    model,
    tokenizer,
    instances: Sequence[dict],
    reference_labels: dict[str, dict],
    device: str = "cuda",
    max_actions: int = MAX_ENV_ACTIONS,
    allow_retry: bool = True,
    use_history: bool = True,
    observation_context: str = "contextual",
) -> tuple[list[dict], dict]:
    """Run blind greedy evaluation for one model and emit rich detail rows."""
    validate_action_limit(max_actions)
    if observation_context not in {"contextual", "legacy"}:
        raise ValueError(f"unknown observation context: {observation_context}")

    env = TWXEnv()
    detail_rows: list[dict] = []
    stats: dict[str, dict] = defaultdict(
        lambda: {
            "n": 0,
            "success": 0,
            "steps_success": [],
            "actions": 0,
            "invalid": 0,
            "unparsed": 0,
            "retries": 0,
        }
    )

    try:
        for index, instance in enumerate(instances):
            iid = _instance_id(instance, index)
            game = instance["game"]
            seed = int(instance["seed"])
            fold = instance.get("fold", "test")
            params = instance.get("params", "")

            env.reset(game, seed, fold=fold, params=params)
            task_text = instance.get("task") or env.task
            initial_observation = env.observation
            initial_inventory = list(env.inventory)
            initial_valid_actions = list(env.valid_actions)

            history: list[tuple[str, str]] = []
            predicted_actions: list[str] = []
            raw_outputs: list[str] = []
            turn_traces: list[dict] = []
            invalid = 0
            unparsed = 0
            retries = 0
            step = None

            for step_index in range(max_actions):
                obs_before = env.observation
                inv_before = list(env.inventory)
                valid_before = list(env.valid_actions)
                prompt = render_prompt(
                    task_text,
                    obs_before,
                    inv_before,
                    valid_before,
                    history if use_history else [],
                    tokenizer=tokenizer,
                    max_prompt_tokens=MAX_PROMPT_TOKENS,
                    initial_observation=(
                        initial_observation
                        if observation_context == "contextual" and use_history
                        else None
                    ),
                )
                decision = _act_detailed(
                    model,
                    tokenizer,
                    prompt,
                    valid_before,
                    device,
                    allow_retry=allow_retry,
                )
                action = decision["action"]
                parsed = decision["parsed"]
                retries += decision["retries"]

                step = env.step(action)
                predicted_actions.append(action)
                raw_outputs.append(decision["final_raw_output"])
                history.append((action, step.observation))

                if step.invalid:
                    invalid += 1
                if not parsed:
                    unparsed += 1

                turn_traces.append(
                    {
                        "step": step_index + 1,
                        "observation_before": obs_before,
                        "inventory_before": inv_before,
                        "valid_actions": valid_before,
                        "prompt": prompt,
                        "raw_output": decision["raw_output"],
                        "repair_output": decision["repair_output"],
                        "predicted_action": action,
                        "parsed": parsed,
                        "retried": decision["retries"] > 0,
                        "observation_after": step.observation,
                        "invalid": step.invalid,
                        "score_after": float(step.score),
                        "success": bool(step.success),
                        "failure": bool(step.failure),
                    }
                )
                if step.success or step.failure or step_index + 1 == max_actions:
                    break

            success = bool(step is not None and step.success)
            failure = bool(step is not None and step.failure)
            final_score = float(step.score) if step is not None else 0.0
            steps = len(predicted_actions)

            detail_rows.append(
                {
                    "model": stage_key,
                    "model_label": stage_label,
                    "model_dir": str(model_dir),
                    "id": iid,
                    "game": game,
                    "seed": seed,
                    "fold": fold,
                    "params": params,
                    "input": {
                        "task": task_text,
                        "initial_observation": initial_observation,
                        "initial_inventory": initial_inventory,
                        "initial_valid_actions": initial_valid_actions,
                    },
                    "prediction": {
                        "actions": predicted_actions,
                        "raw_outputs": raw_outputs,
                        "steps": steps,
                        "final_score": final_score,
                        "invalid_actions": invalid,
                        "unparsed_actions": unparsed,
                        "retries": retries,
                    },
                    "label": reference_labels.get(
                        iid, {"target_success": True, "target_score": 1.0}
                    ),
                    "is_correct": success,
                    "failure": failure,
                    "turns": turn_traces,
                }
            )

            bucket = stats[game]
            bucket["n"] += 1
            bucket["success"] += int(success)
            bucket["actions"] += steps
            bucket["invalid"] += invalid
            bucket["unparsed"] += unparsed
            bucket["retries"] += retries
            if success:
                bucket["steps_success"].append(steps)

            if (index + 1) % 20 == 0:
                print(
                    f"[benchmark:{stage_key}] {index + 1}/{len(instances)}",
                    flush=True,
                )
    finally:
        env.close()

    metrics: dict[str, dict] = {}
    for game_key, _ in GAME_COLUMNS:
        values = stats.get(game_key)
        if not values or values["n"] == 0:
            metrics[game_key] = {
                "n": 0,
                "correct": 0,
                "accuracy": None,
                "avg_steps_on_success": 0.0,
                "invalid_action_ratio": 0.0,
                "unparsed": 0,
                "retries": 0,
            }
            continue
        successes = values["steps_success"]
        metrics[game_key] = {
            "n": values["n"],
            "correct": values["success"],
            "accuracy": values["success"] / values["n"],
            "avg_steps_on_success": (
                sum(successes) / len(successes) if successes else 0.0
            ),
            "invalid_action_ratio": (
                values["invalid"] / values["actions"] if values["actions"] else 0.0
            ),
            "unparsed": values["unparsed"],
            "retries": values["retries"],
        }

    present_accuracies = [
        metrics[game_key]["accuracy"]
        for game_key, _ in GAME_COLUMNS
        if metrics[game_key]["accuracy"] is not None
    ]
    total_n = sum(metrics[game_key]["n"] for game_key, _ in GAME_COLUMNS)
    total_correct = sum(metrics[game_key]["correct"] for game_key, _ in GAME_COLUMNS)
    metrics["overall"] = {
        "n": total_n,
        "correct": total_correct,
        "micro_accuracy": total_correct / total_n if total_n else 0.0,
        "macro_accuracy": (
            sum(present_accuracies) / len(present_accuracies)
            if present_accuracies
            else 0.0
        ),
    }
    return detail_rows, metrics


def _display_width(text: str) -> int:
    width = 0
    for char in text:
        width += 2 if unicodedata.east_asian_width(char) in {"W", "F"} else 1
    return width


def _pad_display(text: str, target_width: int, align: str = "left") -> str:
    pad = max(0, target_width - _display_width(text))
    if align == "right":
        return " " * pad + text
    return text + " " * pad


def _format_cell(game_metric: dict) -> str:
    n = int(game_metric.get("n", 0))
    if n == 0 or game_metric.get("accuracy") is None:
        return "N/A (0/0)"
    correct = int(game_metric.get("correct", 0))
    accuracy = float(game_metric["accuracy"]) * 100.0
    return f"{accuracy:6.2f}% ({correct}/{n})"


def format_accuracy_matrix(all_metrics: dict[str, dict]) -> str:
    """Format the 4 (models) x 2 (games) overall accuracy matrix for stdout."""
    row_header = "模型 (Model)"
    col_headers = [title for _, title in GAME_COLUMNS]

    table_rows: list[tuple[str, list[str]]] = []
    for stage_key, stage_label in MODEL_SPECS:
        stage_metrics = all_metrics.get(stage_key, {})
        cells = [
            _format_cell(stage_metrics.get(game_key, {}))
            for game_key, _ in GAME_COLUMNS
        ]
        table_rows.append((stage_label, cells))

    first_col_width = max(
        _display_width(row_header),
        *(_display_width(label) for label, _ in table_rows),
    )
    col_widths = [
        max(
            _display_width(col_headers[col_idx]),
            *(_display_width(cells[col_idx]) for _, cells in table_rows),
        )
        for col_idx in range(len(GAME_COLUMNS))
    ]

    header_line = (
        _pad_display(row_header, first_col_width)
        + " | "
        + " | ".join(
            _pad_display(col_headers[i], col_widths[i])
            for i in range(len(GAME_COLUMNS))
        )
    )
    separator_line = (
        "-" * first_col_width
        + "-+-"
        + "-+-".join("-" * width for width in col_widths)
    )
    border_line = "=" * len(separator_line)

    lines = [
        border_line,
        "总体准确率矩阵 (4 Models x 2 Games Overall Accuracy)",
        border_line,
        header_line,
        separator_line,
    ]
    for label, cells in table_rows:
        line = (
            _pad_display(label, first_col_width)
            + " | "
            + " | ".join(
                _pad_display(cells[i], col_widths[i], align="right")
                for i in range(len(GAME_COLUMNS))
            )
        )
        lines.append(line)
    lines.append(border_line)
    return "\n".join(lines)


def _default_instances_path() -> Path:
    selftest = SELFTEST_DATA / "test_alt.jsonl"
    if selftest.is_file():
        return selftest
    return INSTANCES / "test.jsonl"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Base, SFT, GRPO, and DPO models on a TextWorldExpress "
            "test set, print the 4x2 accuracy matrix, and save per-example details."
        )
    )
    parser.add_argument(
        "--instances",
        type=Path,
        default=_default_instances_path(),
        help="path to the TA test JSONL/JSON file (or self-test test_alt.jsonl)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS / "ta_eval_details.jsonl",
        help="output JSONL path for detailed per-example results across all 4 models",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=None,
        help="optional output JSON path for the 4x2 matrix & metrics summary",
    )
    parser.add_argument("--base-model", type=Path, default=BASE_MODEL_DIR)
    parser.add_argument("--sft-model", type=Path, default=SFT_DIR / "merged")
    parser.add_argument("--grpo-model", type=Path, default=GRPO_DIR / "merged")
    parser.add_argument("--dpo-model", type=Path, default=DPO_DIR / "merged")
    parser.add_argument(
        "--max-actions",
        type=int,
        default=MAX_ENV_ACTIONS,
        choices=range(1, MAX_ENV_ACTIONS + 1),
    )
    parser.add_argument(
        "--observation-context",
        choices=("contextual", "legacy"),
        default="contextual",
    )
    parser.add_argument("--limit", type=nonnegative_int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--no-retry", action="store_true")
    parser.add_argument("--no-history", action="store_true")
    return parser


def run_benchmark(args: argparse.Namespace) -> tuple[list[dict], dict]:
    from code.train.model import is_adapter_dir, load_eval_model, set_seed

    instances = load_test_instances(Path(args.instances))
    if args.limit:
        instances = instances[: args.limit]
    if not instances:
        raise ValueError("no test instances left to evaluate")

    stage_paths = {
        "base": resolve_stage_model_dir(Path(args.base_model)),
        "sft": resolve_stage_model_dir(Path(args.sft_model), SFT_DIR),
        "grpo": resolve_stage_model_dir(Path(args.grpo_model), GRPO_DIR),
        "dpo": resolve_stage_model_dir(Path(args.dpo_model), DPO_DIR),
    }

    missing = [
        f"{stage_key} ({path})"
        for stage_key, path in stage_paths.items()
        if not path.is_dir()
    ]
    if missing:
        raise FileNotFoundError(
            "missing model directories before evaluation: " + ", ".join(missing)
        )

    reference_labels = collect_reference_labels(instances)

    all_details: list[dict] = []
    all_metrics: dict[str, dict] = {}
    for stage_key, stage_label in MODEL_SPECS:
        model_path = stage_paths[stage_key]
        print(
            f"[benchmark] loading {stage_label} from {model_path} ...",
            flush=True,
        )
        set_seed(args.seed)
        base_for_adapter = args.base_model if is_adapter_dir(model_path) else None
        model, tokenizer = load_eval_model(
            model_path, base_dir=base_for_adapter, device=args.device
        )
        try:
            rows, metrics = evaluate_stage(
                stage_key=stage_key,
                stage_label=stage_label,
                model_dir=model_path,
                model=model,
                tokenizer=tokenizer,
                instances=instances,
                reference_labels=reference_labels,
                device=args.device,
                max_actions=args.max_actions,
                allow_retry=not args.no_retry,
                use_history=not args.no_history,
                observation_context=args.observation_context,
            )
            all_details.extend(rows)
            all_metrics[stage_key] = metrics
        finally:
            del model, tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    output_path = Path(args.output)
    write_jsonl(output_path, all_details)

    summary_path = (
        Path(args.summary)
        if args.summary is not None
        else output_path.with_suffix(".summary.json")
    )
    matrix_payload = {
        stage_key: {
            game_key: all_metrics[stage_key][game_key]["accuracy"]
            for game_key, _ in GAME_COLUMNS
        }
        for stage_key, _ in MODEL_SPECS
    }
    summary = {
        "instances_path": str(args.instances),
        "num_instances": len(instances),
        "details_path": str(output_path),
        "models": {key: str(path) for key, path in stage_paths.items()},
        "accuracy_matrix": matrix_payload,
        "metrics": all_metrics,
    }
    write_json(summary_path, summary)

    print()
    print(format_accuracy_matrix(all_metrics))
    print(f"[benchmark] detailed results: {output_path}")
    print(f"[benchmark] summary metrics:  {summary_path}")
    return all_details, summary


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    run_benchmark(args)


if __name__ == "__main__":
    main()
