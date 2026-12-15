"""Message Writer: a first message to one person, grounded in what research
found about their company and in the sender's own goal. It writes; the person
approves before it is kept, and nothing is ever sent from here."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from app.llm.factory import structured
from app.llm.registry import ModelChoice
from app.prompts.loader import load_prompt


class Message(BaseModel):
    subject: str = Field(min_length=1, max_length=200)
    body: str = Field(min_length=1, max_length=6000)


async def write(
    choice: ModelChoice,
    *,
    sender: dict[str, Any],
    company: dict[str, Any],
    person: dict[str, Any],
    angle: str,
) -> Message:
    prompt = load_prompt(
        "message_writer",
        sender=json.dumps(sender)[:3000],
        company=json.dumps(company)[:6000],
        person=json.dumps(person)[:1000],
        angle=angle[:500] or "none given",
    )
    answer = await structured(choice, Message).ainvoke(prompt.text)
    return Message.model_validate(answer)
