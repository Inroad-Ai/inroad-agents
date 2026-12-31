"""The one way agents read a model's output, whatever the provider. Providers
shape content differently (a string; a list of text, thinking and tool parts;
streamed chunks of either). Every agent goes through here, never through
`message.content`. A new provider is supported once tests/llm/test_output.py
passes for its shapes."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import BaseMessage

from app.llm.registry import ModelChoice


def text_of(message: BaseMessage | Any) -> str:
    """The visible text of a message or a streamed chunk: text parts only,
    never thinking or tool-call parts."""
    text = getattr(message, "text", "")
    if isinstance(text, str):
        return str(text)
    # Older langchain-core exposed text() as a method only.
    return str(text()) if callable(text) else ""


def answered_by(message: BaseMessage, choice: ModelChoice) -> str:
    """The provider and model that wrote a message: the choice, or the fallback that stood in."""
    name = str(message.response_metadata.get("model_name") or choice.model)
    for each in (choice, *choice.fallbacks):
        if name.startswith(each.model):
            return f"{each.provider}:{each.model}"
    # Some providers answer with another name for the model that was asked for.
    return name if choice.fallbacks else f"{choice.provider}:{choice.model}"
