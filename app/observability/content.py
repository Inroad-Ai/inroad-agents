"""Reads text out of saved model input and output. Calls are saved as the
model library dumped them, so every reader here is defensive: an unknown
shape gives an empty string, never an error."""

from __future__ import annotations

from typing import Any

_PERSON = {"human", "user", "HumanMessage", "HumanMessageChunk"}
# Jobs where a person typed the first message. In every other job the model's
# first input is our own instructions, which must never be shown as "asked".
TYPED_BY_PERSON = {"chat_turn", "intake"}
_ANSWER_LENGTH = 300


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            _text(part.get("text")) if isinstance(part, dict) else _text(part) for part in content
        ]
        return "\n".join(p for p in parts if p)
    return ""


def _message(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    data = value.get("data")
    return {**value, **data} if isinstance(data, dict) else value


def _messages(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, list):
        return [m for item in value for m in _messages(item)]
    found = _message(value)
    if found is None:
        return []
    # A generation result wraps its message.
    if "message" in found and isinstance(found["message"], dict):
        return _messages(found["message"])
    if "generations" in found:
        return _messages(found["generations"])
    return [found]


def last_person_text(saved_input: Any) -> str:
    """The last thing the person said in a model call's input."""
    if isinstance(saved_input, str):
        return saved_input.strip()
    for message in reversed(_messages(saved_input)):
        role = message.get("type") or message.get("role")
        if role in _PERSON:
            text = _text(message.get("content"))
            if text:
                return text
    return ""


def asked_text(kind: str, saved_input: Any) -> str:
    """What the person asked, read from the model's first input; empty for jobs
    the person did not type into."""
    return last_person_text(saved_input) if kind in TYPED_BY_PERSON else ""


def described_input(value: Any) -> str:
    """A job's own input in plain words, ids left out: "industry: fintech"."""
    if not isinstance(value, dict):
        return ""
    parts = [
        f"{key.replace('_', ' ')}: {item}"
        for key, item in value.items()
        if not key.endswith("_id")
        and isinstance(item, str | int | float)
        and not isinstance(item, bool)
        and str(item).strip()
    ]
    return ", ".join(parts)


def _schema_answer(name: str, args: Any) -> str:
    """A schema'd answer (the model filled a form such as `Tailoring`) as one
    line: what it filled in, and how many items each list holds."""
    if not isinstance(args, dict):
        return name
    parts = []
    for key, value in args.items():
        label = key.replace("_", " ")
        if isinstance(value, list):
            parts.append(f"{label} ({len(value)})")
        elif isinstance(value, str | int | float) and not isinstance(value, bool):
            parts.append(f"{label}: {value}")
    text = f"{name}: " + ", ".join(parts) if parts else name
    return text if len(text) <= _ANSWER_LENGTH else text[: _ANSWER_LENGTH - 1].rstrip() + "…"


def answer_text(saved_output: Any) -> str:
    """What the model answered: its text, the form it filled in, or the tools it
    asked to use. Our answer schemas are classes (`Tailoring`); tools are
    snake_case functions (`web_search`)."""
    if isinstance(saved_output, str):
        return saved_output.strip()
    for message in reversed(_messages(saved_output)):
        text = _text(message.get("content")) or _text(message.get("text"))
        if text:
            return text
        calls = message.get("tool_calls")
        if isinstance(calls, list):
            for c in calls:
                if (
                    isinstance(c, dict)
                    and isinstance(c.get("name"), str)
                    and c["name"][:1].isupper()
                ):
                    return _schema_answer(c["name"], c.get("args"))
            names = [
                c["name"] for c in calls if isinstance(c, dict) and isinstance(c.get("name"), str)
            ]
            if names:
                return "Asked to use " + ", ".join(names)
    return ""
