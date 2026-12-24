#!/usr/bin/env python
"""Course Agent interface and standalone JSONL evaluation entry point."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.env.prompt import render_prompt
from src.env.protocol import MAX_ENV_ACTIONS


class Agent:
    """Run one local, merged model in the environment owned by the caller."""

    def __init__(self, model_dir: str):
        import torch

        from src.train.model import is_adapter_dir, load_eval_model

        if not Path(model_dir).is_dir():
            raise FileNotFoundError(f"Local model directory not found: {model_dir}")
        if is_adapter_dir(model_dir):
            raise ValueError("Agent requires a merged model. Merge the LoRA adapter first.")
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model, self._tokenizer = load_eval_model(model_dir, device=self._device)
        self._task_description: str | None = None

    def reset(self, task: str, task_description: str) -> None:
        """Start a new episode without reloading the model."""
        if task not in ("sorting", "mapreader"):
            raise ValueError(f"Unsupported task: {task}")
        self._task_description = task_description.strip() or task
        self._initial_observation: str | None = None
        self._history: list[tuple[str, str]] = []
        self._pending_action: str | None = None
        self._steps = 0

    def act(self, observation: str, valid_actions: list[str]) -> str | None:
        """Return a legal model choice, or None when no action can be offered."""
        if self._task_description is None or self._steps >= MAX_ENV_ACTIONS:
            return None

        # The caller supplies the result of the previous action on this turn.
        if self._initial_observation is None:
            self._initial_observation = observation
        if self._pending_action is not None:
            self._history.append((self._pending_action, observation))
            self._pending_action = None
        if not valid_actions:
            return None

        from src.eval.evaluate import act as choose_action

        prompt = render_prompt(
            self._task_description,
            observation,
            inventory=["unknown"],  # The course API has no inventory field.
            valid_actions=valid_actions,
            history=self._history,
            tokenizer=self._tokenizer,
            initial_observation=self._initial_observation,
        )
        action, parsed, _, _ = choose_action(
            self._model, self._tokenizer, prompt, valid_actions, self._device
        )
        if not parsed or not action.strip() or action not in valid_actions:
            return None
        self._pending_action = action
        self._steps += 1
        return action


def main(argv: list[str] | None = None) -> int:
    """Execute the shared evaluator for canonical project instances."""
    command = list(sys.argv[1:] if argv is None else argv)
    from src.eval.evaluate import main as evaluate_main

    evaluate_main(command)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
