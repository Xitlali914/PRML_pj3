"""Public-observation continuity checks; no model or JVM is required."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest


spec = importlib.util.spec_from_file_location(
    "project_prompt", Path(__file__).resolve().parents[1] / "code/env/prompt.py"
)
prompt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prompt)

protocol_spec = importlib.util.spec_from_file_location(
    "project_protocol", Path(__file__).resolve().parents[1] / "code/env/protocol.py"
)
protocol = importlib.util.module_from_spec(protocol_spec)
protocol_spec.loader.exec_module(protocol)


class TextTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(char) for char in text]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(value) for value in ids)

    def apply_chat_template(self, messages, **kwargs):
        return "\n".join(message["content"] for message in messages)


class ObservationContextTests(unittest.TestCase):
    def test_map_keeps_the_room_seen_before_reading(self):
        room = "You are in the cellar. To the West you see the library. "
        map_text = "The map reads:\n  The cellar connects to the library.\n"
        history = [("read map", map_text)]
        current, contextual_history = prompt.contextual_observations(room, map_text, history)
        self.assertEqual(current, room.rstrip() + "\n" + map_text)
        self.assertEqual(contextual_history[0][1], current)
        self.assertEqual(history, [("read map", map_text)])

    def test_historical_maps_use_their_own_past_room(self):
        start = "You are in the cellar. To the West you see the library."
        library = "You are in the library. To the East you see the cellar."
        map_text = "The map reads:\n  The cellar connects to the library."
        history = [("read map", map_text), ("move west", library), ("read map", map_text)]
        current, contextual_history = prompt.contextual_observations(start, map_text, history)
        self.assertTrue(contextual_history[0][1].startswith(start + "\n"))
        self.assertNotIn(library, contextual_history[0][1])
        self.assertTrue(contextual_history[2][1].startswith(library + "\n"))
        self.assertEqual(current, contextual_history[2][1])

    def test_no_room_text_is_inferred_from_a_map(self):
        map_text = "The map reads:\n  The cellar connects to the library."
        current, history = prompt.contextual_observations("", map_text, [("read map", map_text)])
        self.assertEqual(current, map_text)
        self.assertEqual(history, [("read map", map_text)])

    def test_separate_calls_do_not_share_room_memory(self):
        map_text = "The map reads:\n  The cellar connects to the library."
        prompt.contextual_observations("You are in the cellar.", map_text, [])
        current, _ = prompt.contextual_observations("", map_text, [])
        self.assertEqual(current, map_text)

    def test_non_map_game_keeps_the_same_prompt(self):
        tokenizer = TextTokenizer()
        state = ("Sort the items.", "You take the wood.", ["wood"],
                 ["put wood in box"], [("take wood", "You take the wood.")])
        old = prompt.render_prompt(*state, tokenizer=tokenizer)
        rendered = prompt.render_prompt(
            *state, tokenizer=tokenizer, initial_observation="You are in the garden."
        )
        self.assertEqual(old, rendered)
        self.assertIn("Current observation:\nYou take the wood.", rendered)
        self.assertIn("History:\n[1] take wood -> You take the wood.", rendered)

    def test_room_context_is_used_within_the_existing_budget(self):
        tokenizer = TextTokenizer()
        room = "You are in the cellar. To the West you see the library."
        map_text = "The map reads:\n  The cellar connects to the library."
        rendered = prompt.render_prompt(
            "Get the coin.", map_text, ["a map"], ["move west"],
            [("read map", map_text)], tokenizer=tokenizer, initial_observation=room,
            max_prompt_tokens=600,
        )
        self.assertIn("Current observation:\n" + room + "\n" + map_text, rendered)
        self.assertLessEqual(len(tokenizer.encode(rendered)), 600)


class ActionBudgetTests(unittest.TestCase):
    def test_budget_accepts_course_limit(self):
        self.assertEqual(protocol.validate_action_limit(10), 10)

    def test_budget_rejects_limit_above_course_maximum(self):
        with self.assertRaises(ValueError):
            protocol.validate_action_limit(11)

    def test_budget_rejects_nonpositive_values(self):
        for value in (0, -1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                protocol.validate_action_limit(value)

    def test_environment_guard_allows_the_last_budgeted_action(self):
        protocol.ensure_action_available(9, 10)

    def test_environment_guard_blocks_the_next_action(self):
        with self.assertRaisesRegex(RuntimeError, "action limit reached"):
            protocol.ensure_action_available(10, 10)


if __name__ == "__main__":
    unittest.main()
