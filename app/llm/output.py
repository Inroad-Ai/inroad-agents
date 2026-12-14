"""The one way agents read a model's output, whatever the provider. Providers
shape content differently (a string; a list of text, thinking and tool parts;
streamed chunks of either). Every agent goes through here, never through
`message.content`. A new provider is supported once tests/llm/test_output.py
passes for its shapes."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import BaseMessage


def text_of(message: BaseMessage | Any) -> str:
    """The visible text of a message or a streamed chunk: text parts only,
    never thinking or tool-call parts."""
    text = getattr(message, "text", "")
    if isinstance(text, str):
        return str(text)
    # Older langchain-core exposed text() as a method only.
    return str(text()) if callable(text) else ""
