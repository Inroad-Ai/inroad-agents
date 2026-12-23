"""The intake agent: one turn of a short conversation that learns who a person is
and what they want. The model reads an answer into the card and proposes the next
question; code checks every quote, every question and decides when it is done."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.agents.intake import rules
from app.agents.intake.card import (
    Card,
    Confidence,
    Fact,
    Journey,
    Path,
    SlotName,
)
from app.agents.intake.rules import NextQuestion, SlotUpdate
from app.llm.factory import structured
from app.llm.registry import ModelChoice
from app.prompts.loader import load_prompt

MAX_ANSWER = 1200


class ModelPath(BaseModel):
    journey: Journey
    confidence: Confidence
    reason: str = ""
    label: str = ""
    who: str = ""
    where: str = ""
    industry: str = ""
    roles: list[str] = Field(default_factory=list)


class ModelQuestion(BaseModel):
    asks: SlotName
    text: str = ""
    choices: list[str] = Field(default_factory=list)


class Reading(BaseModel):
    clear: bool
    updates: list[SlotUpdate] = Field(default_factory=list)
    path: ModelPath
    question: ModelQuestion


def _render_card(card: Card) -> str:
    lines = []
    for name in ("situation", "goal", "field", "place", "constraints"):
        slot = card.slots.get(name)
        lines.append(f"- {name}: {slot.value} ({slot.basis})" if slot else f"- {name}: missing")
    return "\n".join(lines)


def _render_facts(facts: list[Fact]) -> str:
    if not facts:
        return "nothing found"
    return "\n".join(f"- {f.label}: {f.value} ({f.basis})" for f in facts[:12])


def _path(read: ModelPath) -> Path:
    return Path(
        journey=read.journey,
        confidence=read.confidence,
        reason=read.reason.strip()[:200],
        label=read.label.strip()[:60],
        who=read.who.strip()[:120],
        where=read.where.strip()[:120],
        industry=read.industry.strip()[:120],
        roles=[r.strip()[:80] for r in read.roles if r.strip()][:4],
    )


async def turn(
    choice: ModelChoice,
    *,
    card: Card,
    answer: str,
    question: str = "",
    facts: list[Fact] | None = None,
) -> dict[str, Any]:
    """The new card and what to show next: a question, or an ending."""
    text = answer.strip()[:MAX_ANSWER]
    facts = facts if facts is not None else card.facts
    prompt = load_prompt(
        "intake",
        card=_render_card(card),
        asked=", ".join(card.asked) or "nothing yet",
        facts=_render_facts(facts),
        question=question.strip()[:300] or "none, this is their first message",
        answer=text,
    )
    read = Reading.model_validate(await structured(choice, Reading).ainvoke(prompt.text))

    applied = rules.apply_updates(card, read.updates, text)
    card = rules.with_facts(applied.card, facts).model_copy(update={"path": _path(read.path)})

    result: dict[str, Any] = {"dropped": applied.dropped}
    finished = rules.ready(card) or card.questions >= rules.MAX_QUESTIONS
    next_question = None
    if not finished:
        proposed = (
            NextQuestion(**read.question.model_dump()) if read.question.text.strip() else None
        )
        next_question = rules.valid_question(proposed, card) or rules.template_question(card)
        finished = next_question is None

    if finished:
        outcome = rules.ending(card, clear=read.clear)
        result |= {
            "card": card.model_dump(),
            "done": True,
            "question": None,
            "outcome": outcome,
            "journey": card.path.journey if card.path else None,
            "label": card.path.label if card.path and card.path.journey == "general" else "",
            "reason": card.path.reason if card.path else "",
            "details": _details(card.path),
            "options": rules.options_for(card.path) if outcome == "options" else [],
        }
        return result

    assert next_question is not None
    card = card.model_copy(update={"asked": [*card.asked, next_question.asks]})
    result |= {
        "card": card.model_dump(),
        "done": False,
        "question": next_question.model_dump(),
        "outcome": None,
        "journey": None,
        "label": "",
        "reason": "",
        "details": {},
        "options": [],
    }
    return result


def _details(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    found = {"who": path.who, "where": path.where, "industry": path.industry, "roles": path.roles}
    return {k: v for k, v in found.items() if v}
