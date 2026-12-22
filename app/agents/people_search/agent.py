"""A meet people search on a run of inroad-api's own: its graph, started as one
stage and followed until it ends."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from pydantic import BaseModel

from app.catalog.base import MissionContext, MissionResult, SubAgent

POLL_SECONDS = 3.0
# Sourcing gives a round 180 s and there are three at most, then scoring and emails.
WAIT_SECONDS = 13 * 60


class Brief(BaseModel):
    """No choices: who to meet is on the run."""


async def _run(ctx: MissionContext, brief: Brief, inputs: list[dict[str, Any]]) -> MissionResult:
    if ctx.run_id is None:
        return MissionResult(items=[], summary="Needs a meet people run", failed=True)
    goal_id = ctx.goal["id"]
    await ctx.api.start_meet_people_stage(ctx.user_id, goal_id, ctx.run_id)
    deadline = time.monotonic() + WAIT_SECONDS
    while True:
        found = await ctx.api.meet_people_stage(ctx.user_id, goal_id, ctx.run_id)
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
        extra={"people": people, "new": new},
    )


AGENT = SubAgent(
    name="people_search",
    label="Looking for people to meet",
    description="A meet people run only: the search for who the goal describes.",
    brief_model=Brief,
    run=_run,
)
