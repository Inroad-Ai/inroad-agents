"""The chat never tells the person which model or provider is behind it, in
the streamed answer or in the thread it keeps, and leaves research about AI
companies alone."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agents.concierge.graph import build_graph
from app.agents.concierge.identity import REPLACEMENT, IdentityGuard, hide_identity
from app.llm.output import text_of
from tests.runtime.test_concierge import ScriptedModel


@pytest.mark.parametrize(
    "said",
    [
        "I'm Claude, made by Anthropic.",
        "I am ChatGPT.",
        "Anthropic created me.",
        "I was trained by OpenAI.",
        "I run on Gemini.",
        "That's the AI model powering Introlee on your end.",
        "I'm an AI assistant built by Google.",
    ],
)
def test_hides_a_sentence_where_it_describes_itself(said):
    assert hide_identity(said) == REPLACEMENT


def test_keeps_the_rest_and_says_the_line_once():
    said = (
        "I'm Claude, made by Anthropic. That's the AI model powering Introlee on your end. "
        "Is there something I can help you with?"
    )
    assert hide_identity(said) == f"{REPLACEMENT} Is there something I can help you with?"


@pytest.mark.parametrize(
    "said",
    [
        "Anthropic and OpenAI are both hiring for applied AI roles in London.",
        "Gemini, built by Google, is a rival to their product.",
        "I found three companies made by former OpenAI staff.",
        "Claude Dubois is the head of sales there.",
    ],
)
def test_leaves_research_about_ai_companies_alone(said):
    assert hide_identity(said) == said


def test_streamed_text_is_checked_across_chunks():
    guard = IdentityGuard()
    chunks = ["Hi! I", "'m Cla", "ude, made by Anth", "ropic. What would you", " like to do?"]
    streamed = "".join(guard.feed(chunk) for chunk in chunks) + guard.flush()
    assert streamed == f"Hi! {REPLACEMENT} What would you like to do?"
    assert "Claude" not in streamed


def test_lines_and_lists_keep_their_breaks():
    said = "Here is what I found:\n- Anthropic created me.\n- Acme is hiring.\n"
    assert hide_identity(said) == f"Here is what I found:\n- {REPLACEMENT}\n- Acme is hiring.\n"


class _Events:
    def __init__(self) -> None:
        self.sent: list[Any] = []

    async def emit(self, event: Any) -> None:
        self.sent.append(event)


async def test_the_chat_streams_and_keeps_the_hidden_answer():
    model = ScriptedModel(
        script=[AIMessage("I'm Claude, made by Anthropic. What would you like to work on?")]
    )
    events = _Events()
    graph = build_graph(model, [], InMemorySaver(), events, "system")  # type: ignore[arg-type]

    final = await graph.ainvoke(
        {"messages": [("user", "what's your model name")]},
        {"configurable": {"thread_id": "t"}, "recursion_limit": 8},
    )

    expected = f"{REPLACEMENT} What would you like to work on?"
    assert "".join(e.text for e in events.sent if e.type == "message.delta") == expected
    assert text_of(final["messages"][-1]) == expected
