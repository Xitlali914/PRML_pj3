"""Evaluator contract tests that do not load a model or start a JVM."""

from __future__ import annotations

import importlib
import io
from contextlib import redirect_stderr
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


evaluation = importlib.import_module("code.eval.evaluate")


def step(observation: str, *, success: bool = False, invalid: bool = False):
    return SimpleNamespace(
        observation=observation,
        success=success,
        failure=False,
        invalid=invalid,
        score=float(success),
    )


class ScriptedEnvironment:
    def __init__(self, episodes, starts=None):
        self.episodes = episodes
        self.starts = starts or {}
        self.calls = []
        self.reset_calls = []
        self.closed = False

    def reset(self, game, seed, *, fold, params):
        self.reset_calls.append((game, seed, fold, params))
        self.script = self.episodes[(game, seed)]
        self.position = 0
        self.observation = self.starts.get((game, seed), f"start {game} {seed}")
        self.inventory = []
        self.valid_actions = ["continue"]

    def step(self, action):
        self.calls.append(action)
        result = self.script[self.position]
        self.position += 1
        self.observation = result.observation
        return result

    def close(self):
        self.closed = True


def evaluate_with_fake_env(episodes, instances, *, max_actions, action=None):
    env = ScriptedEnvironment(episodes)
    histories = []

    def record_prompt(*args, **kwargs):
        histories.append(list(args[4]))
        return "rendered prompt"

    render = Mock(side_effect=record_prompt)
    render.histories = histories
    act = action or Mock(return_value=("continue", True, "<action>continue</action>", 0))
    with (
        patch.object(evaluation, "TWXEnv", return_value=env),
        patch.object(evaluation, "render_prompt", render),
        patch.object(evaluation, "act", act),
    ):
        rows, metrics = evaluation.evaluate(
            model=None, tokenizer=None, instances=instances,
            device="cpu", max_actions=max_actions,
        )
    return env, render, act, rows, metrics


def instance(game: str, seed: int):
    return {
        "id": f"{game}-{seed}",
        "game": game,
        "seed": seed,
        "fold": "dev",
        "params": "",
        "task": "complete the task",
    }


class TextTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(char) for char in text]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(value) for value in ids)

    def apply_chat_template(self, messages, **kwargs):
        return "\n".join(message["content"] for message in messages)


def test_success_on_last_budgeted_action_is_counted():
    instances = [instance("mapreader", 1)]
    env, _, _, rows, metrics = evaluate_with_fake_env(
        {("mapreader", 1): [step("middle"), step("done", success=True)]},
        instances,
        max_actions=2,
    )

    assert len(env.calls) == 2
    assert rows[0]["success"] is True
    assert rows[0]["steps"] == 2
    assert metrics["mapreader"]["success_rate"] == 1.0


def test_episode_stops_at_budget_and_closes_environment():
    instances = [instance("sorting", 2)]
    env, _, _, rows, _ = evaluate_with_fake_env(
        {("sorting", 2): [step(f"turn {i}") for i in range(10)]},
        instances,
        max_actions=10,
    )

    assert len(env.calls) == 10
    assert rows[0]["success"] is False
    assert rows[0]["steps"] == 10
    assert env.closed is True


def test_instances_start_with_empty_history_and_separate_episode_state():
    instances = [instance("sorting", 3), instance("mapreader", 4)]
    env, render, _, rows, metrics = evaluate_with_fake_env(
        {
            ("sorting", 3): [step("sorted", success=True)],
            ("mapreader", 4): [step("delivered", success=True)],
        },
        instances,
        max_actions=1,
    )

    assert len(env.reset_calls) == 2
    assert render.histories == [[], []]
    assert [row["steps"] for row in rows] == [1, 1]
    assert metrics["overall"]["score"] == 1.0


def test_evaluator_keeps_initial_room_text_with_map_observation():
    room = "You are in the cellar. To the West you see the library."
    map_text = "The map reads:\n  The cellar connects to the library."
    env = ScriptedEnvironment(
        {("mapreader", 6): [step(map_text), step("done", success=True)]},
        starts={("mapreader", 6): room},
    )
    decisions = iter([
        ("read map", True, "<action>read map</action>", 0),
        ("move west", True, "<action>move west</action>", 0),
    ])
    action = Mock(side_effect=lambda *args: next(decisions))
    with (
        patch.object(evaluation, "TWXEnv", return_value=env),
        patch.object(evaluation, "act", action),
    ):
        rows, _ = evaluation.evaluate(
            None, TextTokenizer(), [instance("mapreader", 6)],
            device="cpu", max_actions=2,
        )

    second_prompt = action.call_args_list[1].args[2]
    assert room in second_prompt
    assert map_text in second_prompt
    assert rows[0]["success"] is True


def test_invalid_and_unparsed_action_counts_are_reported():
    instances = [instance("sorting", 5)]
    decisions = iter([
        ("unknown", False, "not an action", 1),
        ("continue", True, "<action>continue</action>", 0),
    ])
    env, _, _, rows, metrics = evaluate_with_fake_env(
        {("sorting", 5): [step("invalid", invalid=True), step("done", success=True)]},
        instances,
        max_actions=2,
        action=Mock(side_effect=lambda *args: next(decisions)),
    )

    assert len(env.calls) == 2
    assert rows[0]["invalid_actions"] == 1
    assert rows[0]["unparsed"] == 1
    assert rows[0]["retries"] == 1
    assert metrics["sorting"]["invalid_action_ratio"] == 0.5
    assert metrics["sorting"]["unparsed"] == 1
    assert metrics["sorting"]["retries"] == 1


def test_action_limit_above_course_budget_is_rejected_before_environment_start():
    with patch.object(evaluation, "TWXEnv") as environment_factory:
        with unittest.TestCase().assertRaisesRegex(ValueError, "between 1 and 10"):
            evaluation.evaluate(None, None, [], max_actions=11)
    environment_factory.assert_not_called()


def test_cli_rejects_negative_limit_instead_of_slicing_from_the_end():
    with redirect_stderr(io.StringIO()):
        with unittest.TestCase().assertRaises(SystemExit) as error:
            evaluation.build_parser().parse_args([
                "--model-dir", "model",
                "--instances", "instances.jsonl",
                "--output", "results.jsonl",
                "--limit", "-1",
            ])
    assert error.exception.code == 2


def test_merged_model_loader_import_does_not_require_training_only_peft():
    model_module = importlib.import_module("code.train.model")
    assert callable(model_module.load_eval_model)


def test_malformed_model_output_gets_one_repair_attempt():
    tokenizer = SimpleNamespace(eos_token="<|im_end|>")
    with patch.object(
        evaluation,
        "generate_text",
        side_effect=["no tags", "<action>take coin</action>"],
    ) as generate:
        result = evaluation.act(
            model=None,
            tokenizer=tokenizer,
            prompt="prompt",
            valid_actions=["take coin"],
            device="cpu",
        )

    assert result == ("take coin", True, "<action>take coin</action>", 1)
    assert generate.call_count == 2
    assert "valid action" in generate.call_args_list[1].args[2]


def load_tests(loader, standard_tests, pattern):
    """Keep the test suite runnable with only the standard library runner."""
    functions = [
        (name, value)
        for name, value in globals().items()
        if name.startswith("test_") and callable(value)
    ]
    return unittest.TestSuite(
        unittest.FunctionTestCase(function, description=name)
        for name, function in functions
    )
