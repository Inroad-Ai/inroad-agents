"""A meet people search on a run of inroad-api's own: its graph, started as one
stage and followed until it ends. On a goal outside the four journeys no such run exists
yet, so the search opens one with who the plan says to look for, and ends it."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import Any

from pydantic import BaseModel, Field

from app.catalog.base import MissionContext, MissionResult, SubAgent
from app.connectors.base import ConnectorUnavailable

logger = logging.getLogger(__name__)

POLL_SECONDS = 3.0
# Sourcing gives a round 180 s and there are three at most, then scoring and emails.
WAIT_SECONDS = 13 * 60


# Another of the person's searches may still be ending, such as the one for the goal
# before they edited it.
BUSY_TRIES = 12
BUSY_RETRY_SECONDS = 10.0


class Brief(BaseModel):
    """Who to meet, unless the run already says it."""

    who: str = Field(default="", max_length=200)
    why: str = Field(default="", max_length=500)
    where: list[str] = Field(default_factory=list, max_length=5)


async def _open(ctx: MissionContext, brief: Brief) -> uuid.UUID | None:
    for left in range(BUSY_TRIES - 1, -1, -1):
        try:
            return await ctx.api.open_meet_people_run(
                ctx.user_id, ctx.goal["id"], words=brief.model_dump()
            )
        except ConnectorUnavailable as exc:
            if exc.status != 409 or not left:
                logger.warning(
                    "people_search.not_opened", extra={"extra_fields": {"status": exc.status}}
                )
                return None
        await asyncio.sleep(BUSY_RETRY_SECONDS)
    return None


async def _run(ctx: MissionContext, brief: Brief, inputs: list[dict[str, Any]]) -> MissionResult:
    if ctx.run_id is not None:
        return await _follow(ctx, ctx.run_id)
    run_id = await _open(ctx, brief) if brief.who else None
    if run_id is None:
        return MissionResult(items=[], summary="The people search could not start", failed=True)
    status, error = "failed", "missions_failed"
    try:
        result = await _follow(ctx, run_id)
        if not result.failed:
            status, error = "completed", ""
        return result
    finally:
        await ctx.api.finish_run(run_id, ctx.user_id, status, error or None)


async def _follow(ctx: MissionContext, run_id: uuid.UUID) -> MissionResult:
    goal_id = ctx.goal["id"]
    await ctx.api.start_meet_people_stage(ctx.user_id, goal_id, run_id)
    deadline = time.monotonic() + WAIT_SECONDS
    while True:
        found = await ctx.api.meet_people_stage(ctx.user_id, goal_id, run_id)
        if found.get("status") in ("done", "failed") or time.monotonic() > deadline:
            break
        await asyncio.sleep(POLL_SECONDS)
    if found.get("status") != "done":
        return MissionResult(items=[], summary="The people search did not finish", failed=True)
    counts = found.get("counts") or {}
    people, new = int(counts.get("people", 0)), int(counts.get("new", 0))
    return MissionResult(
        items=[],
        summary=f"{people} people to meet found, {new} new",
        extra={"people": people, "new": new}
        | ({"with_email": counts["with_email"]} if "with_email" in counts else {}),
    )


def _label(brief: Brief) -> str:
    return f"Looking for {brief.who}"[:90] if brief.who else "Looking for people to meet"


AGENT = SubAgent(
    name="people_search",
    label="Looking for people to meet",
    description="The search for people a goal describes. Brief: who, why, where.",
    brief_model=Brief,
    run=_run,
    label_of=_label,
)
