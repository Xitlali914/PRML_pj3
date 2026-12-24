"""Unit tests for the 4-model TA benchmark runner (no GPU or weights needed)."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from code.data.io_utils import read_json, read_jsonl, write_jsonl
from code.eval import benchmark


class FakeTokenizer:
    eos_token = "<|im_end|>"

    def encode(self, text, add_special_tokens=False):
        return [ord(ch) for ch in text]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(value) for value in ids)

    def apply_chat_template(self, messages, **kwargs):
        return "\n".join(msg["content"] for msg in messages)


class FakeBenchmarkEnv:
    def __init__(self):
        self._env = SimpleNamespace(
            load=lambda game, params: None,
            reset=lambda seed, gameFold, generateGoldPath: ("", {}),
            getGoldActionSequence=lambda: [
                "look around",
                "task",
                "read map",
                "put coin in box",
            ],
        )

    def reset(self, game, seed, fold="test", params=""):
        self.game = game
        self.observation = (
            "You are in the kitchen. To the East you see the hall."
            if game == "mapreader"
            else "Sort two items."
        )
        self.inventory = ["map"] if game == "mapreader" else []
        self.valid_actions = (
            ["read map", "put coin in box"]
            if game == "mapreader"
            else ["take 1 apple", "put 1 apple in box"]
        )
        self.task = f"complete {game}"

    def step(self, action):
        valid = action in self.valid_actions
        done = (
            (self.game == "sorting" and action == "put 1 apple in box")
            or (self.game == "mapreader" and action == "put coin in box")
        )
        obs = "The map reads:\n  kitchen connects to hall." if action == "read map" else "ok"
        if not valid:
            obs = "Unknown action"
        return SimpleNamespace(
            observation=obs,
            score=1.0 if done else 0.0,
            success=done,
            failure=False,
            invalid=not valid,
        )

    def close(self):
        pass


class BenchmarkTests(unittest.TestCase):
    def test_four_models_matrix_and_detailed_output_records(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dirs = {}
            for name in ("base", "sft", "grpo", "dpo"):
                folder = root / name
                folder.mkdir()
                (folder / "config.json").write_text("{}", encoding="utf-8")
                model_dirs[name] = folder

            instances_path = root / "ta_test.jsonl"
            write_jsonl(
                instances_path,
                [
                    {"game": "sorting", "seed": 20001, "fold": "test"},
                    {"game": "mapreader", "seed": 20201, "fold": "test"},
                ],
            )
            details_path = root / "details.jsonl"

            def fake_load_eval_model(model_dir, base_dir=None, device="cpu"):
                return SimpleNamespace(tag=Path(model_dir).name), FakeTokenizer()

            def fake_generate(model, tokenizer, prompt, device, max_new_tokens=48, **kw):
                tag = model.tag
                if tag == "base":
                    return "<action>invalid move</action>"
                if tag == "sft":
                    if "complete sorting" in prompt:
                        return "<action>put 1 apple in box</action>"
                    return "<action>invalid move</action>"
                # grpo and dpo solve both in this stub
                if "complete sorting" in prompt:
                    return "<action>put 1 apple in box</action>"
                return "<action>put coin in box</action>"

            args = benchmark.build_parser().parse_args(
                [
                    "--instances",
                    str(instances_path),
                    "--output",
                    str(details_path),
                    "--base-model",
                    str(model_dirs["base"]),
                    "--sft-model",
                    str(model_dirs["sft"]),
                    "--grpo-model",
                    str(model_dirs["grpo"]),
                    "--dpo-model",
                    str(model_dirs["dpo"]),
                    "--max-actions",
                    "1",
                    "--device",
                    "cpu",
                ]
            )

            with (
                patch.object(benchmark, "TWXEnv", FakeBenchmarkEnv),
                patch("code.train.model.load_eval_model", side_effect=fake_load_eval_model),
                patch.object(benchmark, "generate_text", side_effect=fake_generate),
            ):
                rows, summary = benchmark.run_benchmark(args)

            self.assertEqual(len(rows), 8)  # 4 models x 2 test examples
            saved_rows = read_jsonl(details_path)
            self.assertEqual(len(saved_rows), 8)

            # Verify required fields on every detailed record: input, prediction, label, is_correct
            for record in saved_rows:
                self.assertIn("input", record)
                self.assertIn("prediction", record)
                self.assertIn("label", record)
                self.assertIn("is_correct", record)
                self.assertIn("turns", record)
                self.assertTrue(record["turns"])

            # Verify 4x2 accuracy matrix values
            matrix = summary["accuracy_matrix"]
            self.assertEqual(matrix["base"], {"sorting": 0.0, "mapreader": 0.0})
            self.assertEqual(matrix["sft"], {"sorting": 1.0, "mapreader": 0.0})
            self.assertEqual(matrix["grpo"], {"sorting": 1.0, "mapreader": 1.0})
            self.assertEqual(matrix["dpo"], {"sorting": 1.0, "mapreader": 1.0})

            rendered = benchmark.format_accuracy_matrix(summary["metrics"])
            for row_title in ("基模 (Base)", "SFT 后 (SFT)", "GRPO 后 (GRPO)", "DPO 后 (DPO)"):
                self.assertIn(row_title, rendered)
            self.assertIn("Sorting", rendered)
            self.assertIn("Map Reader", rendered)

            # Verify non-essential mapreader prefix ('look around', 'task') was stripped in label
            map_record = next(r for r in saved_rows if r["game"] == "mapreader")
            self.assertEqual(
                map_record["label"]["reference_actions"],
                ["read map", "put coin in box"],
            )

            summary_file = read_json(details_path.with_suffix(".summary.json"))
            self.assertEqual(summary_file["num_instances"], 2)

    def test_json_array_input_and_adapter_fallback_resolution(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            json_path = root / "ta_array.json"
            json_path.write_text(
                json.dumps([{"game": "sorting", "seed": 20005}]),
                encoding="utf-8",
            )
            loaded = benchmark.load_test_instances(json_path)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["seed"], 20005)

            stage_root = root / "sft"
            adapter_dir = stage_root / "adapter"
            adapter_dir.mkdir(parents=True)
            (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
            resolved = benchmark.resolve_stage_model_dir(
                stage_root / "merged", stage_root
            )
            self.assertEqual(resolved, adapter_dir)


if __name__ == "__main__":
    unittest.main()
