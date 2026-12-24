"""Outcome-preference DPO for model-generated TextWorldExpress actions."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim import AdamW

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from code.data.io_utils import read_json, read_jsonl, write_json, write_jsonl  # noqa: E402
from code.env.protocol import MAX_ENV_ACTIONS  # noqa: E402
from code.paths import BASE_MODEL_DIR, DPO_DATA, DPO_DIR, INSTANCES, SFT_DIR  # noqa: E402
from code.train.model import (  # noqa: E402
    load_eval_model,
    load_trainable_adapter,
    load_tokenizer,
    merge_adapter,
    save_adapter,
    set_seed,
)
from code.train.rollout import RolloutEngine  # noqa: E402

BUCKETS = [
    ("sorting", 3),
    ("sorting", 4),
    ("sorting", 5),
    ("mapreader", 1),
    ("mapreader", 2),
    ("mapreader", 3),
]


def adapter_sha256(adapter_dir: Path) -> str:
    weights = adapter_dir / "adapter_model.safetensors"
    if not weights.is_file():
        raise FileNotFoundError(f"LoRA weights not found: {weights}")
    digest = hashlib.sha256()
    with weights.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_preferences(instance: dict, trajectories: list) -> list[dict]:
    candidates_by_prompt: dict[tuple[int, ...], list[dict]] = defaultdict(list)

    for trajectory_index, trajectory in enumerate(trajectories):
        if trajectory.reward is None:
            continue
        reward = float(trajectory.reward.total)
        seen_prompts: set[tuple[int, ...]] = set()
        for turn in trajectory.turns:
            if turn.action_len <= 0 or len(turn.input_ids) <= turn.action_len:
                continue
            prompt_ids = tuple(turn.input_ids[:-turn.action_len])
            if prompt_ids in seen_prompts:
                continue
            seen_prompts.add(prompt_ids)
            completion_ids = turn.input_ids[-turn.action_len :]
            candidates_by_prompt[prompt_ids].append(
                {
                    "completion_ids": completion_ids,
                    "reward": reward,
                    "success": bool(trajectory.success),
                    "trajectory_index": trajectory_index,
                    "reference_logp": float(sum(turn.old_logp)),
                }
            )

    preferences = []
    for prompt_ids, candidates in candidates_by_prompt.items():
        if len(candidates) < 2:
            continue
        chosen = max(candidates, key=lambda item: (item["success"], item["reward"]))
        chosen_rank = (chosen["success"], chosen["reward"])
        rejected = min(
            (
                item
                for item in candidates
                if item["completion_ids"] != chosen["completion_ids"]
            ),
            key=lambda item: (item["success"], item["reward"]),
            default=None,
        )
        if rejected is None:
            continue
        if chosen_rank <= (rejected["success"], rejected["reward"]):
            continue
        preferences.append(
            {
                "fold": "train",
                "game": instance["game"],
                "seed": int(instance["seed"]),
                "prompt_ids": list(prompt_ids),
                "chosen_ids": chosen["completion_ids"],
                "rejected_ids": rejected["completion_ids"],
                "chosen_ref_logp": chosen["reference_logp"],
                "rejected_ref_logp": rejected["reference_logp"],
                "chosen_reward": chosen["reward"],
                "rejected_reward": rejected["reward"],
                "chosen_success": chosen["success"],
                "rejected_success": rejected["success"],
            }
        )
    return preferences


def load_training_buckets(instances_dir: Path) -> dict[tuple[str, int], list[dict]]:
    buckets: dict[tuple[str, int], list[dict]] = {key: [] for key in BUCKETS}
    for game, filename, difficulty_key in (
        ("sorting", "sorting_train.jsonl", "size"),
        ("mapreader", "mapreader_train.jsonl", "distance"),
    ):
        for instance in read_jsonl(instances_dir / filename):
            if instance.get("fold") != "train":
                raise ValueError(f"non-training instance in {filename}")
            bucket = (game, int(instance["difficulty"][difficulty_key]))
            if bucket not in buckets:
                raise ValueError(f"unexpected training bucket: {bucket}")
            buckets[bucket].append(instance)
    empty = [bucket for bucket, rows in buckets.items() if not rows]
    if empty:
        raise RuntimeError(f"empty training buckets: {empty}")
    return buckets


def collect(args: argparse.Namespace) -> None:
    if args.output.exists() or Path(str(args.output) + ".meta.json").exists():
        raise FileExistsError(f"refusing to overwrite preference data: {args.output}")
    set_seed(args.seed)
    buckets = load_training_buckets(args.instances_dir)
    rng = random.Random(args.seed)
    instances = []
    for bucket in BUCKETS:
        rows = buckets[bucket]
        count = min(args.instances_per_bucket, len(rows))
        instances.extend(rng.sample(rows, count))
    rng.shuffle(instances)

    model, tokenizer = load_eval_model(
        args.policy_adapter, base_dir=args.base_model, device=args.device
    )
    model.eval()
    engine = RolloutEngine(
        model,
        tokenizer,
        device=args.device,
        group_size=args.group_size,
        max_actions=args.max_actions,
        max_new_tokens=args.max_new_tokens,
        temperature=1.0,
        progress_weight=args.progress_weight,
        invalid_weight=args.invalid_weight,
    )
    preferences = []
    try:
        for index, instance in enumerate(instances, start=1):
            trajectories = engine.run_group(instance, group_size=args.group_size)
            preferences.extend(make_preferences(instance, trajectories))
            if index % 20 == 0:
                print(
                    f"[dpo-collect] instances={index}/{len(instances)} "
                    f"preferences={len(preferences)}",
                    flush=True,
                )
    finally:
        engine.close()
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not preferences:
        raise RuntimeError(
            "no preference pairs were found; increase instances-per-bucket or "
            "inspect rollout diversity"
        )
    write_jsonl(args.output, preferences)
    write_json(
        Path(str(args.output) + ".meta.json"),
        {
            "fold": "train",
            "instances_per_bucket": args.instances_per_bucket,
            "instances_used": len(instances),
            "group_size": args.group_size,
            "max_actions": args.max_actions,
            "max_new_tokens": args.max_new_tokens,
            "progress_weight": args.progress_weight,
            "invalid_weight": args.invalid_weight,
            "seed": args.seed,
            "behavior_adapter": str(args.policy_adapter),
            "behavior_adapter_sha256": adapter_sha256(args.policy_adapter),
            "preference_count": len(preferences),
            "preference_rule": "same exact prompt; success then episode reward",
            "sampling_temperature": 1.0,
        },
    )
    print(f"[dpo-collect] wrote {len(preferences)} pairs to {args.output}")


def collate_sequences(
    sequences: list[tuple[list[int], list[int]]], pad_token_id: int, device: str
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    max_length = max(len(prompt) + len(completion) for prompt, completion in sequences)
    max_completion = max(len(completion) for _, completion in sequences)
    input_ids, attention_masks, completion_masks = [], [], []
    for prompt, completion in sequences:
        if not prompt or not completion:
            raise ValueError("DPO prompt and completion must be non-empty")
        full = prompt + completion
        left_padding = max_length - len(full)
        input_ids.append([pad_token_id] * left_padding + full)
        attention_masks.append([0] * left_padding + [1] * len(full))
        completion_masks.append(
            [0] * (max_completion - len(completion)) + [1] * len(completion)
        )
    batch = {
        "input_ids": torch.tensor(input_ids, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(attention_masks, dtype=torch.long, device=device),
    }
    mask = torch.tensor(completion_masks, dtype=torch.float32, device=device)
    return batch, mask


def sequence_log_probs(
    model, sequences: list[tuple[list[int], list[int]]], pad_token_id: int, device: str
) -> torch.Tensor:
    batch, completion_mask = collate_sequences(sequences, pad_token_id, device)
    max_completion = completion_mask.shape[1]
    outputs = model(
        **batch,
        logits_to_keep=max_completion + 1,
    )
    logits = outputs.logits[:, :-1, :].float()
    labels = batch["input_ids"][:, -max_completion:]
    if logits.shape[1] != max_completion:
        raise RuntimeError(
            f"unexpected logits length {logits.shape[1]} for {max_completion} "
            "completion tokens"
        )
    token_log_probs = F.log_softmax(logits, dim=-1).gather(
        -1, labels.unsqueeze(-1)
    ).squeeze(-1)
    return (token_log_probs * completion_mask).sum(dim=-1)


def evaluate_dev(
    base_model: Path,
    adapter_dir: Path,
    dev_instances: Path,
    output_dir: Path,
    device: str,
) -> None:
    instances = read_jsonl(dev_instances)
    if not instances or any(instance.get("fold") != "dev" for instance in instances):
        raise ValueError("DPO checkpoint selection requires a dev-only instance file")
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    command = [
        sys.executable,
        "-m",
        "code.eval.evaluate",
        "--model-dir",
        str(adapter_dir),
        "--base-model",
        str(base_model),
        "--instances",
        str(dev_instances),
        "--output",
        str(output_dir / "dev.jsonl"),
        "--metrics",
        str(output_dir / "dev.metrics.json"),
        "--device",
        device,
        "--observation-context",
        "contextual",
    ]
    subprocess.run(command, cwd=str(ROOT), env=env, check=True)


def train(args: argparse.Namespace) -> None:
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite DPO output: {args.output_dir}")
    metadata_path = Path(str(args.preferences) + ".meta.json")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"preference metadata not found: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("fold") != "train":
        raise ValueError("DPO preferences must be generated from the train fold")
    if metadata.get("behavior_adapter_sha256") != adapter_sha256(args.sft_adapter):
        raise ValueError("preference reference adapter does not match --sft-adapter")
    preferences = read_jsonl(args.preferences)
    if not preferences or any(row.get("fold") != "train" for row in preferences):
        raise ValueError("DPO training accepts non-empty train-fold preferences only")
    dev_instances = read_jsonl(args.dev_instances)
    if not dev_instances or any(row.get("fold") != "dev" for row in dev_instances):
        raise ValueError("DPO checkpoint selection requires a dev-only instance file")

    set_seed(args.seed)
    args.output_dir.mkdir(parents=True)
    tokenizer = load_tokenizer(args.base_model)
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        raise ValueError("tokenizer must define a pad token")
    model = load_trainable_adapter(args.base_model, args.sft_adapter, args.device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError("DPO model has no trainable parameters")

    optimizer = AdamW(trainable, lr=args.lr, weight_decay=0.0)
    order = list(range(len(preferences)))
    rng = random.Random(args.seed)
    log_path = args.output_dir / "train.jsonl"
    with log_path.open("w", encoding="utf-8", newline="\n") as log:
        model.train()
        optimizer.zero_grad(set_to_none=True)
        batch_count = (len(order) + args.batch_size - 1) // args.batch_size
        updates = 0
        for epoch in range(args.epochs):
            rng.shuffle(order)
            epoch_losses = []
            for batch_index, start in enumerate(
                range(0, len(order), args.batch_size), start=1
            ):
                rows = [preferences[index] for index in order[start : start + args.batch_size]]
                batch_size = len(rows)
                chosen_sequences = [
                    (row["prompt_ids"], row["chosen_ids"]) for row in rows
                ]
                rejected_sequences = [
                    (row["prompt_ids"], row["rejected_ids"]) for row in rows
                ]
                sequence_pairs = chosen_sequences + rejected_sequences
                log_probs = sequence_log_probs(
                    model, sequence_pairs, pad_token_id, args.device
                )
                chosen_logp = log_probs[:batch_size]
                rejected_logp = log_probs[batch_size:]
                chosen_ref = torch.tensor(
                    [row["chosen_ref_logp"] for row in rows],
                    dtype=torch.float32,
                    device=args.device,
                )
                rejected_ref = torch.tensor(
                    [row["rejected_ref_logp"] for row in rows],
                    dtype=torch.float32,
                    device=args.device,
                )
                preference_logits = args.beta * (
                    (chosen_logp - chosen_ref) - (rejected_logp - rejected_ref)
                )
                loss = -F.logsigmoid(preference_logits).mean()
                accumulation = min(
                    args.grad_accum,
                    batch_count - ((batch_index - 1) // args.grad_accum) * args.grad_accum,
                )
                (loss / accumulation).backward()
                epoch_losses.append(float(loss.detach()))

                if batch_index % args.grad_accum == 0 or batch_index == batch_count:
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    updates += 1

            record = {
                "epoch": epoch + 1,
                "loss": sum(epoch_losses) / len(epoch_losses),
                "updates": updates,
                "preference_pairs": len(preferences),
            }
            log.write(json.dumps(record, sort_keys=True) + "\n")
            log.flush()
            print(f"[dpo-train] {record}", flush=True)

    adapter_dir = args.output_dir / "adapter"
    save_adapter(model, adapter_dir, tokenizer)
    del trainable, optimizer, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    config = {
        "base_model": str(args.base_model),
        "sft_adapter": str(args.sft_adapter),
        "preferences": str(args.preferences),
        "preference_pairs": len(preferences),
        "epochs": args.epochs,
        "lr": args.lr,
        "beta": args.beta,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "observation_context": "contextual",
        "seed": args.seed,
    }
    write_json(args.output_dir / "config.json", config)
    evaluate_dev(
        args.base_model, adapter_dir, args.dev_instances, args.output_dir, args.device
    )
    dev_metrics = read_json(args.output_dir / "dev.metrics.json")
    merge_adapter(args.base_model, adapter_dir, args.output_dir / "merged", tokenizer)
    write_json(
        args.output_dir / "result.json",
        {
            "dev_score": dev_metrics.get("overall", {}).get("score", 0.0),
            "sorting": dev_metrics.get("sorting", {}),
            "mapreader": dev_metrics.get("mapreader", {}),
            "config": config,
        },
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    collect_parser = commands.add_parser(
        "collect", help="collect train-fold on-policy preference pairs"
    )
    collect_parser.add_argument("--base-model", type=Path, default=BASE_MODEL_DIR)
    collect_parser.add_argument(
        "--policy-adapter", type=Path, default=SFT_DIR / "adapter"
    )
    collect_parser.add_argument("--instances-dir", type=Path, default=INSTANCES)
    collect_parser.add_argument(
        "--output",
        type=Path,
        default=DPO_DATA / "preferences.jsonl",
        help="output train-fold preference JSONL",
    )
    collect_parser.add_argument("--instances-per-bucket", type=int, default=50)
    collect_parser.add_argument("--group-size", type=int, default=8)
    collect_parser.add_argument(
        "--max-actions",
        type=int,
        default=MAX_ENV_ACTIONS,
        choices=range(1, MAX_ENV_ACTIONS + 1),
    )
    collect_parser.add_argument("--max-new-tokens", type=int, default=48)
    collect_parser.add_argument("--progress-weight", type=float, default=0.5)
    collect_parser.add_argument("--invalid-weight", type=float, default=0.05)
    collect_parser.add_argument("--seed", type=int, default=4321)
    collect_parser.add_argument("--device", default="cuda")
    collect_parser.set_defaults(func=collect)

    train_parser = commands.add_parser("train", help="train DPO on preference pairs")
    train_parser.add_argument("--base-model", type=Path, default=BASE_MODEL_DIR)
    train_parser.add_argument(
        "--sft-adapter", type=Path, default=SFT_DIR / "adapter"
    )
    train_parser.add_argument(
        "--preferences", type=Path, default=DPO_DATA / "preferences.jsonl"
    )
    train_parser.add_argument("--dev-instances", type=Path, default=INSTANCES / "dev.jsonl")
    train_parser.add_argument("--output-dir", type=Path, default=DPO_DIR)
    train_parser.add_argument("--epochs", type=int, default=1)
    train_parser.add_argument("--lr", type=float, default=5e-6)
    train_parser.add_argument("--beta", type=float, default=0.1)
    train_parser.add_argument("--batch-size", type=int, default=1)
    train_parser.add_argument("--grad-accum", type=int, default=1)
    train_parser.add_argument("--seed", type=int, default=4321)
    train_parser.add_argument("--device", default="cuda")
    train_parser.set_defaults(func=train)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "collect":
        if args.instances_per_bucket < 1:
            raise SystemExit("--instances-per-bucket must be positive")
        if args.group_size < 2:
            raise SystemExit("--group-size must be at least 2")
        if args.progress_weight < 0 or args.invalid_weight < 0:
            raise SystemExit("reward weights must be nonnegative")
    else:
        if args.epochs < 1 or args.batch_size < 1:
            raise SystemExit("epochs and batch-size must be positive")
        if args.grad_accum < 1 or args.beta <= 0:
            raise SystemExit("grad-accum and beta must be positive")
        if args.lr <= 0:
            raise SystemExit("learning rate must be positive")
    args.func(args)


if __name__ == "__main__":
    main()
