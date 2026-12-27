"""The Outreach Writer: one message to one person, first or follow-up, for any
journey. It reads what the message may be written from, writes it, and hands it
to inroad-api, whose checker refuses anything the facts don't support; it then
writes again with the reason, up to three times. It never sends."""

from __future__ import annotations

import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, Field

from app.connectors.inroad_api.tools import DraftRefused, DraftRejected, InroadApi
from app.llm.factory import structured
from app.llm.registry import ModelChoice
from app.prompts.loader import load_prompt

logger = logging.getLogger(__name__)

MAX_TRIES = 3


def _body(value: Any) -> Any:
    """The model sometimes writes the subject line into the message as well."""
    return (
        re.sub(r"\A\s*subject:[^\n]*\n+", "", value, flags=re.I)
        if isinstance(value, str)
        else value
    )


Body = Annotated[str, BeforeValidator(_body)]


class Message(BaseModel):
    fact_id: str = Field(description="The id of the one fact the message is built on")
    subject: str
    message: Body = Field(description="The message body only: no greeting, no sign-off")


class FounderMessage(BaseModel):
    subject: str
    message: Body = Field(description="The email, starting with the greeting given")
    linkedin_message: str


@dataclass(frozen=True)
class Written:
    subject: str
    body: str
    # held, scheduled, manual, or why automatic sending left it.
    sending: str


Choose = Callable[[], Awaitable[ModelChoice]]


async def write(
    api: InroadApi,
    choose: Choose,
    user_id: Any,
    goal_id: Any,
    person_id: Any,
    *,
    sequence_index: int = 0,
    angle: str = "",
    hold: bool = False,
) -> Written:
    """Raises DraftRefused (with inroad-api's own words) when no message may be
    written, NotSupported against an inroad-api without these routes."""
    brief = await api.outreach_brief(user_id, goal_id, person_id, sequence_index, angle=angle)
    schema = FounderMessage if brief["format"] == "founder" else Message
    prompt = _prompt(brief, sequence_index=sequence_index, angle=angle)
    model = structured(await choose(), schema)
    note = ""
    for attempt in range(MAX_TRIES):
        answer = schema.model_validate(await model.ainvoke(prompt + note))
        try:
            saved = await api.submit_outreach(
                user_id,
                goal_id,
                person_id,
                sequence_index,
                **answer.model_dump(),
                angle=angle,
                hold=hold,
            )
        except DraftRejected as rejected:
            logger.info(
                "outreach_writer.rejected", extra={"extra_fields": {"attempt": attempt + 1}}
            )
            note = f"\n\nYour last answer was rejected: {rejected.reason}. Write it again."
            continue
        return Written(saved["email_subject"], saved["email_body"], saved["sending"])
    raise DraftRefused(
        "draft_not_usable",
        "We could not write a message that sticks to what we know about this person. Try again.",
    )


def _fact_line(fact: dict[str, Any]) -> str:
    if not fact.get("quotable"):
        return f"- (context only, never say this to them) {fact['text']}"
    where = f" (page: {fact['source_url']})" if fact.get("source_url") else ""
    return f"- [{fact['id']}] strength {fact['strength']}: {fact['text']}{where}"


def _rules(brief: dict[str, Any]) -> str:
    if brief["format"] == "founder":
        return (
            f"Start the email with exactly: {brief['greeting']}\n"
            "Keep the email under 90 words, plain, about their work and the one thing your "
            "product helps with. Never claim other customers, never list features, never "
            "quote their page or give a web address. Write no sign-off: it is added for you. "
            "Also write a shorter LinkedIn message."
        )
    return (
        f"{brief['min_words']} to {brief['max_words']} words, no greeting and no sign-off: "
        "both are added for you. Build the message on one quotable fact, name it in your own "
        "words and give its id as fact_id."
    )


def _earlier(brief: dict[str, Any], sequence_index: int) -> str:
    if not sequence_index:
        return "None: this is a first message."
    sent = "\n\n".join(f"Subject: {m['subject']}\n{m['body']}" for m in brief["earlier"])
    return (
        f"This is follow-up #{sequence_index}. These got no reply. Refer to them in one short "
        "clause, add one new true thing, keep the same small ask or make it smaller, and never "
        f"pressure them.\n\n{sent}"
    )


def _prompt(brief: dict[str, Any], *, sequence_index: int, angle: str) -> str:
    recipient = brief["recipient"]
    facts = "\n".join(_fact_line(f) for f in brief["facts"]) or "See the sender section."
    return load_prompt(
        "outreach_writer",
        purpose=f"{brief['purpose_intro']} {brief['ask_rules']}",
        rules=_rules(brief),
        max_subject=str(brief["max_subject_chars"]),
        recipient=", ".join(
            filter(None, [recipient["name"], recipient.get("title"), recipient.get("org")])
        ),
        facts=facts,
        sender=brief["sender"] or "Nothing known.",
        angle=angle or "none given",
        style=brief["style"] or "",
        earlier=_earlier(brief, sequence_index),
    ).text
