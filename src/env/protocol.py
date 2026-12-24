"""Shared action-budget contract for training and evaluation episodes."""

from __future__ import annotations

MAX_ENV_ACTIONS = 10


def validate_action_limit(value: int) -> int:
    """Return a valid per-instance limit within the course action budget."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("max_actions must be an integer")
    if not 1 <= value <= MAX_ENV_ACTIONS:
        raise ValueError(f"max_actions must be between 1 and {MAX_ENV_ACTIONS}")
    return value


def ensure_action_available(steps_used: int, action_limit: int) -> None:
    """Raise before an environment call would exceed the instance budget."""
    validate_action_limit(action_limit)
    if isinstance(steps_used, bool) or not isinstance(steps_used, int) or steps_used < 0:
        raise ValueError("steps_used must be a nonnegative integer")
    if steps_used >= action_limit:
        raise RuntimeError(f"environment action limit reached ({action_limit})")
