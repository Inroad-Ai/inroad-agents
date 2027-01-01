"""A short summary of one thread, written after each turn, so a new chat
knows what earlier chats covered without loading their messages."""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage

from app.llm.output import text_of
from app.prompts.loader import load_prompt

MAX_CHARS = 600
_TRANSCRIPT_MESSAGES = 20


def _transcript(messages: Sequence[BaseMessage]) -> str:
    lines = []
    for m in messages[-_TRANSCRIPT_MESSAGES:]:
        if isinstance(m, ToolMessage):
            continue  # tool output is long; the answer that used it is enough
        text = text_of(m).strip()
        if text:
            who = "Person" if isinstance(m, HumanMessage) else "IntroLee"
            lines.append(f"{who}: {text[:800]}")
    return "\n".join(lines)


async def summarize(model: BaseChatModel, messages: Sequence[BaseMessage]) -> str:
    prompt = load_prompt("conversation_summarizer", transcript=_transcript(messages)).text
    reply = await model.ainvoke([HumanMessage(prompt)])
    return " ".join(text_of(reply).split())[:MAX_CHARS]
