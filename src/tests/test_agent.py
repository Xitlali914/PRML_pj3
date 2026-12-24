"""Course callback and standalone CLI regression tests, with no model weights."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import run
from src.env.prompt import REPAIR_INSTRUCTION
from src.eval import evaluate


class TextTokenizer:
    eos_token = "<|im_end|>"

    def encode(self, text, add_special_tokens=False):
        return list(text)

    def decode(self, ids, skip_special_tokens=True):
        return "".join(ids)

    def apply_chat_template(self, messages, **kwargs):
        return "\n".join(message["content"] for message in messages)


class AgentTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.model_dir = directory.name
        self.model = object()
        self.tokenizer = TextTokenizer()
        self.enter_patch(patch("torch.cuda.is_available", return_value=False))
        self.load = self.enter_patch(patch(
            "src.train.model.load_eval_model", return_value=(self.model, self.tokenizer)
        ))
        self.generate = self.enter_patch(patch.object(evaluate, "generate_text"))
        self.agent = run.Agent(self.model_dir)

    def enter_patch(self, patcher):
        value = patcher.start()
        self.addCleanup(patcher.stop)
        return value

    def test_sorting_uses_model_and_returns_original_legal_spelling(self):
        self.agent.reset("sorting", "Put the items in order.")
        actions = ["look around", "take 1 apple"]
        self.generate.return_value = "<action>TAKE   1 APPLE.</action>"
        self.assertEqual(self.agent.act("Two items.", actions), actions[1])
        self.generate.assert_called_once()
        model, tokenizer, prompt, device, _ = self.generate.call_args.args
        self.assertIs(model, self.model)
        self.assertIs(tokenizer, self.tokenizer)
        self.assertEqual(device, "cpu")
        self.assertFalse(self.generate.call_args.kwargs["do_sample"])
        self.assertIn("Task: Put the items in order.", prompt)
        self.assertIn("Current observation:\nTwo items.", prompt)
        self.assertIn("Valid actions:\n- look around\n- take 1 apple", prompt)
        self.assertIn("History:\n(none)", prompt)

    def test_map_feedback_and_reset_do_not_leak_between_episodes(self):
        self.agent.reset("mapreader", "Return the coin.")
        room = "You are in the cellar. To the West you see the library."
        map_text = "The map reads:\n  The cellar connects to the library."
        self.generate.side_effect = ["read map", "move west", "look around"]
        self.assertEqual(self.agent.act(room, ["read map"]), "read map")
        self.assertEqual(self.agent.act(map_text, ["move west"]), "move west")
        prompt = self.generate.call_args.args[2]
        self.assertIn(f"Current observation:\n{room}\n{map_text}", prompt)
        self.assertIn("[1] read map ->", prompt)
        self.assertIn("The map reads:", prompt.split("History:")[1])

        self.agent.reset("sorting", "Sort the fruit.")
        self.assertEqual(self.agent.act("New room.", ["look around"]), "look around")
        prompt = self.generate.call_args.args[2]
        self.assertIn("Task: Sort the fruit.", prompt)
        self.assertIn("History:\n(none)", prompt)
        for previous in ("Return the coin", "cellar", "read map", "move west"):
            self.assertNotIn(previous, prompt)
        self.load.assert_called_once_with(self.model_dir, device="cpu")

    def test_failed_repair_returns_none_and_retains_only_executed_history(self):
        self.agent.reset("sorting", "Sort.")
        self.generate.side_effect = ["take apple", "bad", "still bad", "put apple in box"]
        self.assertEqual(self.agent.act("Start.", ["take apple"]), "take apple")
        actions = ["put apple in box"]
        self.assertIsNone(self.agent.act("You took it.", actions))
        self.assertEqual(self.generate.call_count, 3)
        self.assertIn(REPAIR_INSTRUCTION, self.generate.call_args.args[2])
        self.assertEqual(self.agent.act("Try again.", actions), actions[0])
        prompt = self.generate.call_args.args[2]
        self.assertIn("[1] take apple -> You took it.", prompt)
        self.assertNotIn("[2]", prompt)
        self.assertNotIn("bad", prompt)

    def test_only_returned_actions_consume_the_ten_step_budget(self):
        self.agent.reset("mapreader", "Find a coin.")
        self.generate.side_effect = ["bad", "bad", "bad"] + ["look around"] * 11
        self.assertIsNone(self.agent.act("Start.", ["look around"]))
        for _ in range(10):
            self.assertEqual(self.agent.act("Room.", ["look around"]), "look around")
        self.assertIsNone(self.agent.act("Room.", ["look around"]))
        self.assertEqual(self.generate.call_count, 13)
        self.agent.reset("mapreader", "New episode.")
        self.assertEqual(self.agent.act("Room.", ["look around"]), "look around")

    def test_missing_episode_or_empty_actions_skip_generation(self):
        self.assertIsNone(self.agent.act("Start.", ["look around"]))
        with self.assertRaises(ValueError):
            self.agent.reset("unsupported", "Task.")
        self.agent.reset("sorting", "Sort.")
        self.assertIsNone(self.agent.act("Finished.", []))
        self.generate.assert_not_called()

    def test_rejects_adapter_and_missing_local_directory_before_loading(self):
        self.load.reset_mock()
        with self.assertRaises(FileNotFoundError):
            run.Agent(str(Path(self.model_dir) / "missing"))
        (Path(self.model_dir) / "adapter_config.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "merged"):
            run.Agent(self.model_dir)
        self.load.assert_not_called()


class CliTests(unittest.TestCase):
    def test_forwards_standalone_options_unchanged(self):
        args = [
            "--model-dir", "model", "--instances", "dev.jsonl", "--output", "out.jsonl",
            "--metrics", "stats.json", "--no-retry", "--no-history", "--max-actions", "3",
            "--observation-context", "legacy", "--device", "cpu",
        ]
        with patch.object(evaluate, "main") as main:
            self.assertEqual(run.main(args), 0)
        main.assert_called_once_with(args)


if __name__ == "__main__":
    unittest.main()
