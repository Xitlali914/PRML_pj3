"""Chat-template prompt rendering for Qwen3-4B (thinking disabled).

The model provided by the course is the post-trained Qwen3-4B, so every prompt
is rendered through the tokenizer's chat template with ``enable_thinking=False``.
The structured game state is unchanged; only the renderer differs from a base
model setup.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Sequence

MAX_PROMPT_TOKENS = 1536
MAX_HISTORY = 6
MAX_HISTORY_OBS_TOKENS = 120
MAX_ACTION_TOKENS = 48

_MAP_HEADER = "The map reads:"

SYSTEM_PROMPT = (
    "You are an agent playing a text game. At each turn, choose exactly one action. "
    "Reply with the action inside <action></action> and nothing else."
)

_ACTION_RE = re.compile(r"<action>\s*(.*?)\s*</action>", re.IGNORECASE | re.DOTALL)

REPAIR_INSTRUCTION = (
    "Your previous reply was not a valid action. Reply with exactly one action "
    "from the valid actions, inside <action></action>."
)


def _one_line(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _truncate_to_tokens(text: str, tokenizer: Any, max_tokens: int) -> str:
    if tokenizer is None:
        return text
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= max_tokens:
        return text
    return tokenizer.decode(ids[:max_tokens], skip_special_tokens=True)


def _count_tokens(text: str, tokenizer: Any) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def contextual_observations(
    initial_observation: str,
    observation: str,
    history: Sequence[tuple[str, str]],
) -> tuple[str, list[tuple[str, str]]]:
    """Pair map observations with the most recent room text already seen.

    Reading a map replaces the room observation, including its directions.
    Copy public room text forward in chronological order; do not infer a room,
    a route, or an action from the map. The caller keeps raw episode history.
    """
    last_room = initial_observation if "You are in the " in initial_observation else ""
    contextual_history = []
    for action, past_observation in history:
        if "You are in the " in past_observation:
            last_room = past_observation
        shown = past_observation
        if past_observation.startswith(_MAP_HEADER) and last_room:
            shown = last_room.rstrip() + "\n" + past_observation
        contextual_history.append((action, shown))

    current = observation
    if observation.startswith(_MAP_HEADER) and last_room:
        current = last_room.rstrip() + "\n" + observation
    return current, contextual_history


def _user_content(
    task: str,
    observation: str,
    inventory: Sequence[str],
    valid_actions: Sequence[str],
    history: Sequence[tuple[str, str]],
) -> str:
    lines = [
        f"Task: {task.strip()}",
        "",
        "Current observation:",
        observation.strip(),
        "",
        f"Inventory: {', '.join(inventory) if inventory else 'nothing'}",
        "",
        "Valid actions:",
    ]
    lines.extend(f"- {action}" for action in valid_actions)
    lines.extend(["", "History:"])
    if history:
        for index, (action, obs) in enumerate(history, 1):
            lines.append(f"[{index}] {action} -> {obs}")
    else:
        lines.append("(none)")
    return "\n".join(lines)


def _render_chat(
    task: str,
    observation: str,
    inventory: Sequence[str],
    valid_actions: Sequence[str],
    history: Sequence[tuple[str, str]],
    tokenizer: Any,
) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": _user_content(
                task, observation, inventory, valid_actions, history
            ),
        },
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def render_prompt(
    task: str,
    observation: str,
    inventory: Sequence[str],
    valid_actions: Sequence[str],
    history: Sequence[tuple[str, str]],
    tokenizer: Any,
    max_prompt_tokens: int = MAX_PROMPT_TOKENS,
    max_history: int = MAX_HISTORY,
    max_history_obs_tokens: int = MAX_HISTORY_OBS_TOKENS,
    initial_observation: str | None = None,
) -> str:
    """Render one chat prompt.

    History is capped at ``max_history`` steps, each history observation is
    collapsed and truncated, and the final prompt is kept under
    ``max_prompt_tokens`` by dropping old history and then shortening the
    current observation. When ``initial_observation`` is supplied, previously
    seen public room descriptions accompany map observations using only text
    already shown in the current episode; omitting it retains legacy rendering.
    """
    if tokenizer is None:
        raise ValueError("the Qwen3-4B renderer requires a tokenizer")

    if initial_observation is not None:
        observation, history = contextual_observations(
            initial_observation, observation, history
        )

    hist = [
        (action, _one_line(_truncate_to_tokens(obs, tokenizer, max_history_obs_tokens)))
        for action, obs in history
    ][-max_history:] if max_history > 0 else []

    def render(current: str) -> str:
        return _render_chat(task, current, inventory, valid_actions, hist, tokenizer)

    text = render(observation)
    if _count_tokens(text, tokenizer) <= max_prompt_tokens:
        return text

    while hist and _count_tokens(text, tokenizer) > max_prompt_tokens:
        hist.pop(0)
        text = render(observation)
    if _count_tokens(text, tokenizer) <= max_prompt_tokens:
        return text

    ids = tokenizer.encode(observation, add_special_tokens=False)
    lo, hi = 0, len(ids)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        candidate = tokenizer.decode(ids[:mid], skip_special_tokens=True)
        candidate_text = render(candidate)
        if _count_tokens(candidate_text, tokenizer) <= max_prompt_tokens:
            lo = mid
        else:
            hi = mid - 1
    observation = tokenizer.decode(ids[:lo], skip_special_tokens=True)
    return render(observation)


def target_text(action: str, tokenizer: Any) -> str:
    return f"<action>{action}</action>{tokenizer.eos_token}"


def repair_prompt(prompt: str, tokenizer: Any) -> str:
    """Append a corrective user turn after a malformed assistant reply."""
    eos = tokenizer.eos_token
    return (
        prompt
        + eos
        + "\n<|im_start|>user\n"
        + REPAIR_INSTRUCTION
        + eos
        + "\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def _normalise(text: str) -> str:
    text = text.strip().strip("\"'`")
    text = text.rstrip(".")
    return re.sub(r"\s+", " ", text.lower()).strip()


def parse_action(text: str, valid_actions: Iterable[str]) -> tuple[str, bool]:
    """Extract one action from a model reply."""
    matches = _ACTION_RE.findall(text or "")
    if matches:
        candidate = matches[-1]
    else:
        candidate = ""
        for line in (text or "").splitlines():
            if line.strip():
                candidate = line
                break
    candidate = candidate.strip()
    normalised = _normalise(candidate)
    for action in valid_actions:
        if _normalise(action) == normalised:
            return action, True
    return candidate, False
