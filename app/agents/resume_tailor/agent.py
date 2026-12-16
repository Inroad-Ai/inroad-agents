"""Resume Tailor: how the person's resume meets one role's requirements, with
evidence from the resume, and edits to the resume's own lines that would
show that better. Grounded: an edit to a line the resume does not have, word
for word, is dropped."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.llm.factory import structured
from app.llm.registry import ModelChoice
from app.prompts.loader import load_prompt


class Requirement(BaseModel):
    req: str = Field(max_length=200)
    you: Literal["Strong", "Some", "Missing"]
    # Where the resume shows it, or why it does not.
    evidence: str = Field(max_length=400)


class Change(BaseModel):
    # The resume section the line is in, e.g. the employer's name.
    where: str = Field(max_length=200)
    before: str = Field(max_length=1500)
    after: str = Field(max_length=1500)


class Tailoring(BaseModel):
    requirements: list[Requirement] = Field(default_factory=list, max_length=12)
    changes: list[Change] = Field(default_factory=list, max_length=8)


def _resume_text(data: dict[str, Any]) -> str:
    resume = data.get("resume") or {}
    parts = [resume.get("summary") or ""]
    parts += [w.get("description") or "" for w in resume.get("work_history") or []]
    parts += [p.get("description") or "" for p in resume.get("projects") or []]
    return " ".join(" ".join(parts).split())


def ground(found: Tailoring, data: dict[str, Any]) -> Tailoring:
    text = _resume_text(data)
    changes = [
        c
        for c in found.changes
        if c.before.strip() and " ".join(c.before.split()) in text and c.after.strip() != c.before
    ]
    return found.model_copy(update={"changes": changes})


async def draft(choice: ModelChoice, data: dict[str, Any]) -> Tailoring:
    """The model's tailoring before grounding, so the caller can say what was dropped."""
    prompt = load_prompt(
        "resume_tailor",
        role=json.dumps(data.get("role"))[:2000],
        company=json.dumps(data.get("company"))[:1500],
        resume=json.dumps(data.get("resume"))[:12000],
    )
    answer = await structured(choice, Tailoring).ainvoke(prompt.text)
    return Tailoring.model_validate(answer)


async def tailor(choice: ModelChoice, data: dict[str, Any]) -> Tailoring:
    return ground(await draft(choice, data), data)
