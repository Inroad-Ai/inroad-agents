"""One contract for every provider's output: agents read text and tool calls
only through app/llm/output.py, so a new provider must pass these shapes."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk

from app.llm.output import text_of

SHAPES = {
    "openai_string": ("Hello", "Hello"),
    "gemini_text_parts": (
        [{"type": "text", "text": "Hel", "extras": {}}, {"type": "text", "text": "lo"}],
        "Hello",
    ),
    "anthropic_thinking_then_text": (
        [{"type": "thinking", "thinking": "plan"}, {"type": "text", "text": "Hello"}],
        "Hello",
    ),
    "tool_use_only": ([{"type": "tool_use", "id": "t1", "name": "x", "input": {}}], ""),
    "empty": ("", ""),
}


@pytest.mark.parametrize("name", list(SHAPES))
@pytest.mark.parametrize("cls", [AIMessage, AIMessageChunk])
def test_text_of_every_provider_shape(name, cls):
    content, expected = SHAPES[name]
    assert text_of(cls(content=content)) == expected


def test_text_of_streamed_gemini_chunks_adds_up():
    chunks = [
        AIMessageChunk(content=[{"type": "text", "text": "Hel"}]),
        AIMessageChunk(content=[{"type": "text", "text": "lo"}]),
    ]
    assert "".join(text_of(c) for c in chunks) == "Hello"


def test_no_agent_reads_model_content_directly():
    """Provider shapes differ; only app/llm/output.py may read them."""
    import re
    from pathlib import Path

    app = Path(__file__).resolve().parents[2] / "app"
    offenders = [
        str(path.relative_to(app))
        for path in app.rglob("*.py")
        if path.name != "output.py"
        and re.search(r"\b(chunk|message|msg|result|reply|full)\.content\b", path.read_text())
    ]
    assert offenders == []
