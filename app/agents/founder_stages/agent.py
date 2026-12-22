"""A founder run handed to agents, as four missions over inroad-api's own
founder pipeline: the customer search, a buyer at the best customers, their
emails (with the founder's own keys, which stay in inroad-api), then saving
the result where the Customers screen reads it. Each mission starts its stage
and follows it until it ends."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from pydantic import BaseModel

from app.catalog.base import MissionContext, MissionResult, SubAgent

POLL_SECONDS = 3.0
# A customer search reads many sites; buyers and emails are bounded in inroad-api.
# Together inside the plan job's 25 minutes (app/jobs/worker.py).
WAIT_SECONDS = {"search": 13 * 60, "buyers": 5 * 60, "emails": 5 * 60}


class Brief(BaseModel):
    """No choices: the founder's product and customer types are on the run."""


async def _follow(ctx: MissionContext, stage: str) -> dict[str, Any]:
    goal_id = ctx.goal["id"]
    await ctx.api.start_founder_stage(ctx.user_id, goal_id, ctx.run_id, stage)
    deadline = time.monotonic() + WAIT_SECONDS[stage]
    while True:
        found: dict[str, Any] = await ctx.api.founder_stage(ctx.user_id, goal_id, ctx.run_id, stage)
        if found.get("status") in ("done", "failed") or time.monotonic() > deadline:
            return found
        await asyncio.sleep(POLL_SECONDS)


def _counts(found: dict[str, Any]) -> dict[str, int]:
    return found.get("counts") or {}


async def _search(ctx: MissionContext, brief: Brief, inputs: list[dict[str, Any]]) -> MissionResult:
    if ctx.run_id is None:
        return MissionResult(items=[], summary="Needs a founder run", failed=True)
    found = await _follow(ctx, "search")
    if found.get("status") != "done":
        return MissionResult(items=[], summary="The customer search did not finish", failed=True)
    return MissionResult(
        items=[], summary=f"{_counts(found).get('customers', 0)} possible customers found"
    )


async def _buyers(ctx: MissionContext, brief: Brief, inputs: list[dict[str, Any]]) -> MissionResult:
    if ctx.run_id is None:
        return MissionResult(items=[], summary="Needs a founder run", failed=True)
    found = await _follow(ctx, "buyers")
    if found.get("status") != "done":
        # A missing buyer never loses the customers the search found.
        return MissionResult(items=[], summary="Could not name a person to write to this time")
    return MissionResult(
        items=[], summary=f"a person to write to at {_counts(found).get('with_person', 0)}"
    )


async def _emails(ctx: MissionContext, brief: Brief, inputs: list[dict[str, Any]]) -> MissionResult:
    if ctx.run_id is None:
        return MissionResult(items=[], summary="Needs a founder run", failed=True)
    found = await _follow(ctx, "emails")
    if found.get("status") != "done":
        return MissionResult(items=[], summary="Could not look up emails this time")
    return MissionResult(items=[], summary=f"{_counts(found).get('with_email', 0)} emails found")


async def _save(ctx: MissionContext, brief: Brief, inputs: list[dict[str, Any]]) -> MissionResult:
    if ctx.run_id is None:
        return MissionResult(items=[], summary="Needs a founder run", failed=True)
    try:
        counts = await ctx.api.save_founder_result(ctx.user_id, ctx.goal["id"], ctx.run_id)
    except Exception:  # noqa: BLE001 - nothing to save means the run failed; the plan records it
        return MissionResult(items=[], summary="Nothing to save", failed=True)
    customers = counts.get("customers", 0)
    return MissionResult(
        items=[], summary=f"{customers} customers saved", extra={"customers": customers}
    )


CUSTOMER_SEARCH = SubAgent(
    name="customer_search",
    label="Searching for customers",
    description="A founder run only: the full customer search for the founder's product.",
    brief_model=Brief,
    run=_search,
)
BUYER_PICKER = SubAgent(
    name="buyer_picker",
    label="Naming a person to write to",
    description="A founder run only: the buyer at each of the best customers.",
    brief_model=Brief,
    run=_buyers,
)
EMAIL_FINDER = SubAgent(
    name="email_finder",
    label="Finding their emails",
    description="A founder run only: emails for the named buyers, with the founder's keys.",
    brief_model=Brief,
    run=_emails,
)
FOUNDER_SAVER = SubAgent(
    name="founder_saver",
    label="Saving your customers",
    description="A founder run only: saves the customers found to the goal.",
    brief_model=Brief,
    run=_save,
)
