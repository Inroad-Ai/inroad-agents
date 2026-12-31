"""A job search run as two missions over inroad-api's own job search: the
search (its discovery, opportunity index and fit rules for every career
field), then saving and researching what fit. Each mission starts its stage
and follows it until it ends, so an agent run finds what the fixed pipeline
would."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from pydantic import BaseModel

from app.catalog.base import MissionContext, MissionResult, SubAgent

POLL_SECONDS = 3.0
# Together well inside the plan job's 15 minute limit (app/jobs/worker.py), with
# room for context, planning and polls. The search is two sourcing discoveries
# (180 s each); saving researches each company it saves.
WAIT_SECONDS = {"search": 6 * 60, "save": 7 * 60}


class Brief(BaseModel):
    """No choices: the roles, place and field come from the goal in inroad-api."""


async def _follow(ctx: MissionContext, stage: str) -> dict[str, Any]:
    assert ctx.run_id is not None
    goal_id = ctx.goal["id"]
    await ctx.api.start_job_search_stage(ctx.user_id, goal_id, ctx.run_id, stage)
    deadline = time.monotonic() + WAIT_SECONDS[stage]
    while True:
        found: dict[str, Any] = await ctx.api.job_search_stage(
            ctx.user_id, goal_id, ctx.run_id, stage
        )
        if found.get("status") in ("done", "failed") or time.monotonic() > deadline:
            return found
        await asyncio.sleep(POLL_SECONDS)


def _count(found: dict[str, Any], key: str) -> int:
    value = (found.get("counts") or {}).get(key, 0)
    return value if isinstance(value, int) else 0


def _plural(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


async def _search(ctx: MissionContext, brief: Brief, inputs: list[dict[str, Any]]) -> MissionResult:
    if ctx.run_id is None:
        return MissionResult(items=[], summary="Needs a job search run", failed=True)
    found = await _follow(ctx, "search")
    if found.get("status") != "done":
        return MissionResult(items=[], summary="The job search did not finish", failed=True)
    fit = _count(found, "candidates")
    preview = [p for p in found.get("preview") or [] if isinstance(p, dict) and p.get("domain")]
    return MissionResult(
        items=[{"domain": p["domain"], "role": p.get("role")} for p in preview],
        summary=f"{_plural(fit, 'company fits', 'companies fit')} your search",
        extra={"candidates": fit},
    )


async def _save(ctx: MissionContext, brief: Brief, inputs: list[dict[str, Any]]) -> MissionResult:
    if ctx.run_id is None:
        return MissionResult(items=[], summary="Needs a job search run", failed=True)
    searched = await ctx.api.job_search_stage(ctx.user_id, ctx.goal["id"], ctx.run_id, "search")
    if searched.get("status") != "done":
        # Never start saving over a search that failed or is still going.
        return MissionResult(
            items=[], summary="Nothing to save: the search did not finish", failed=True
        )
    found = await _follow(ctx, "save")
    if found.get("status") != "done":
        return MissionResult(items=[], summary="Could not save the companies found", failed=True)
    saved, researched = _count(found, "saved"), _count(found, "researched")
    return MissionResult(
        items=[],
        summary=f"{_plural(saved, 'company', 'companies')} saved, {researched} researched",
        extra={"saved": saved, "researched": researched},
    )


JOB_SEARCH = SubAgent(
    name="job_search",
    label="Searching for companies that fit",
    description="A job search run only: IntroLee's own search for the person's roles and place.",
    brief_model=Brief,
    run=_search,
)
JOB_SAVER = SubAgent(
    name="job_saver",
    label="Saving and researching them",
    description="A job search run only: saves what fit to the goal and researches each one.",
    brief_model=Brief,
    run=_save,
)
