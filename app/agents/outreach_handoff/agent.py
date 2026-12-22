"""Ends a plan that found people: one Outreach Writer per person, several at
once, for the goal's best people without a message. What gets sent follows the
person's sending mode; nothing here sends."""

from __future__ import annotations

import asyncio
import logging
from functools import partial
from typing import Any

from pydantic import BaseModel, Field

from app.agents.outreach_writer import agent as outreach_writer
from app.catalog.base import MissionContext, MissionResult, SubAgent
from app.connectors.inroad_api.tools import DraftRefused, NotSupported
from app.core.logging import exception_fields
from app.llm.registry import resolve
from app.llm.roles import AgentRole

logger = logging.getLogger(__name__)


class Brief(BaseModel):
    limit: int = Field(default=3, ge=1, le=10)


async def _run(ctx: MissionContext, brief: Brief, inputs: list[dict[str, Any]]) -> MissionResult:
    goal_id = ctx.goal["id"]
    contacts = await ctx.api.fresh_contacts(ctx.user_id, goal_id, brief.limit)
    choose = partial(resolve, ctx.user_id, AgentRole.WRITER, ctx.keys)

    async def one(contact: dict[str, Any]) -> str:
        try:
            written = await outreach_writer.write(
                ctx.api, choose, ctx.user_id, goal_id, str(contact["person_id"])
            )
        except DraftRefused:
            return "refused"
        except NotSupported:
            return "failed"
        except Exception as exc:  # noqa: BLE001 - one person's draft must not stop the rest
            logger.warning("handoff.draft_failed", extra={"extra_fields": exception_fields(exc)})
            return "failed"
        return "scheduled" if written.sending == "scheduled" else "written"

    outcomes = await asyncio.gather(*(one(c) for c in contacts))
    counts = {k: outcomes.count(k) for k in ("scheduled", "refused", "failed")}
    written = outcomes.count("written") + counts["scheduled"]
    return MissionResult(
        items=[],
        summary=_summary(written, counts["scheduled"], counts["refused"]),
        extra={"written": written, "scheduled": counts["scheduled"], "refused": counts["refused"]},
    )


def _summary(written: int, scheduled: int, refused: int) -> str:
    if not written and not refused:
        return "No one new to write to yet"
    text = f"{written} message{'' if written == 1 else 's'} written"
    if scheduled:
        text += f" ({scheduled} scheduled to send)"
    if refused:
        text += f", {refused} without enough to say"
    return text


AGENT = SubAgent(
    name="outreach_handoff",
    label="Writing to the best people",
    description="Drafts a first message to the best people found. Brief: limit.",
    brief_model=Brief,
    run=_run,
)
