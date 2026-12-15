"""The Concierge's fixed tool list, built per turn. Every call is wrapped in a
live tool event; anything that changes something only proposes it, and the
person approves through the approval card."""

from __future__ import annotations

import json
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.tools import BaseTool, StructuredTool
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession

from app.context.builder import ContextPack
from app.conversations import approvals
from app.core.deps import Tools
from app.memory import repository as memory_repository
from app.streaming.emitter import Emitter
from app.streaming.events import ApprovalRequired, BlockEvent, MemoryProposed

Section = Literal["identity", "story", "work", "offers", "constraints", "preferences", "private"]


@dataclass
class TurnDeps:
    user_id: uuid.UUID
    db: AsyncSession
    redis: Redis
    tools: Tools
    pack: ContextPack
    emitter: Emitter


def _company_items(companies: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "title": c.get("name") or c["domain"],
            "sub": " · ".join(
                p
                for p in (
                    c.get("industry"),
                    c.get("country"),
                    f"{c['open_jobs']} open roles" if c.get("open_jobs") else None,
                )
                if p
            )
            or c["domain"],
            "href": f"https://{c['domain']}",
            "source": "inroad_data",
        }
        for c in companies
    ]


_EMPTY = {"hiring": False, "remote": False, "country": None}


async def _widening(
    search: Callable[[dict[str, Any]], Awaitable[list[dict[str, Any]]]],
    filters: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Run the search; while it finds nothing, drop the set filters one at a
    time in the order given. Returns the results and the filters dropped."""
    current = dict(filters)
    widened: list[str] = []
    found = await search(current)
    for name in filters:
        if found or current[name] == _EMPTY[name]:
            continue
        current[name] = _EMPTY[name]
        widened.append(name)
        found = await search(current)
    return found, widened


def _clip(result: dict[str, Any]) -> str:
    return json.dumps(result, default=str)[:6000]


def build_tools(d: TurnDeps) -> list[BaseTool]:
    async def ask_approval(kind: str, payload: dict[str, Any], title: str, detail: str) -> str:
        approval_id = await approvals.create(d.redis, user_id=d.user_id, kind=kind, payload=payload)
        await d.emitter.emit(
            ApprovalRequired(
                approval_id=approval_id,
                block={
                    "kind": "confirm",
                    "approvalId": approval_id,
                    "title": title,
                    "detail": detail,
                    "action": kind,
                },
            )
        )
        return f"Proposed. Waiting for the person to approve ({title})."

    async def search_companies(
        query: str, country: str | None = None, hiring_only: bool = False
    ) -> str:
        """Search Inroad's company data by name, industry, product or description.
        Use short queries (one to three words, e.g. "payments", "dental software").
        country is a two-letter code like GB or PK. hiring_only keeps companies
        with open roles. If nothing matches, the filters are dropped one at a
        time and `widened` says which were dropped."""
        async with d.emitter.tool(
            "search_companies", "Searching our company data", query
        ) as progress:
            filters = {"hiring": hiring_only, "country": country}
            found, widened = await _widening(
                lambda f: d.tools.sourcing.search_companies(q=query, **f, limit=10), filters
            )
            progress.done(f"Found {len(found)} companies", sources=len(found))
        if found:
            await d.emitter.emit(
                BlockEvent(block={"kind": "items", "items": _company_items(found)})
            )
        return _clip({"companies": found, "widened": widened})

    async def search_jobs(role: str, country: str | None = None, remote_only: bool = False) -> str:
        """Search open job postings in Inroad's job index by role title (e.g.
        "data scientist"). If nothing matches, the filters are dropped one at a
        time and `widened` says which were dropped."""
        async with d.emitter.tool("search_jobs", "Searching open roles", role) as progress:
            filters = {"remote": remote_only, "country": country}
            found, widened = await _widening(
                lambda f: d.tools.sourcing.search_jobs(q=role, **f, limit=10), filters
            )
            progress.done(f"Found {len(found)} open roles", sources=len(found))
        return _clip({"jobs": found, "widened": widened})

    async def get_company(domain: str) -> str:
        """Everything Inroad holds about one company by its domain: register
        records, open roles and recent signals."""
        async with d.emitter.tool(
            "get_company", "Reading what we hold on a company", domain
        ) as progress:
            record = await d.tools.sourcing.company(domain)
            progress.done(
                "Found it" if record else "Nothing held for that domain", sources=1 if record else 0
            )
        return json.dumps(record, default=str)[:6000] if record else "Nothing held for that domain."

    async def propose_goal(
        journey: Literal["job_seeker", "founder"], title: str, details: str = ""
    ) -> str:
        """Propose a new goal for the person (they approve it)."""
        return await ask_approval(
            "create_goal",
            {"journey": journey, "title": title[:120], "details": details[:500]},
            f"Add the goal: {title}",
            details or journey.replace("_", " "),
        )

    async def propose_goal_order(goal_ids: list[str]) -> str:
        """Propose a new priority order for the person's goals, first = most important."""
        names = {str(g["id"]): g["title"] for g in d.pack.goals}
        order = [names.get(g, g) for g in goal_ids]
        return await ask_approval(
            "reorder_goals",
            {"goal_ids": goal_ids},
            "Change your goal order",
            " → ".join(order),
        )

    async def propose_memory(section: Section, key: str, value: str) -> str:
        """Propose remembering a fact the person told you, for future sessions."""
        fact = await memory_repository.propose(
            d.db,
            user_id=d.user_id,
            section=section,
            key=key[:80],
            value=value[:500],
            source_kind="ask_inroad",
            source_ref=None,
        )
        await d.db.commit()
        await d.emitter.emit(
            MemoryProposed(
                fact_id=str(fact.id), section=section, key=key, value=value, source="ask_inroad"
            )
        )
        return await ask_approval(
            "remember_fact", {"fact_id": str(fact.id)}, "Remember this?", f"{key}: {value}"
        )

    async def propose_start_work(goal_id: str) -> str:
        """Propose starting the agent's work on one of the person's goals now
        (find, check fit and save companies). They approve it."""
        goal = d.pack.goal(goal_id)
        if goal is None:
            return "No goal with that id."
        return await ask_approval(
            "start_plan",
            {"goal_id": goal_id},
            f"Start work on: {goal['title']}",
            "Search, check fit and save the best companies to this goal.",
        )

    async def propose_project(goal_id: str, request: str) -> str:
        """Propose a project for one of the person's goals: Inroad's agents find
        companies, research each, find the right person there and draft a first
        message to each. Drafts wait in Review; nothing is sent. Use it when they
        ask for outreach, messages or drafts, or for a batch of companies worked
        end to end. `request` is what they asked for, in their words."""
        goal = d.pack.goal(goal_id)
        if goal is None:
            return "No goal with that id."
        return await ask_approval(
            "start_project",
            {"goal_id": goal_id, "request": request[:500]},
            f"Start a project: {request[:80]}",
            "Find companies, research each one, find the right person and draft a first "
            "message to each. Drafts wait in Review; nothing is sent.",
        )

    return [
        StructuredTool.from_function(coroutine=fn)
        for fn in (
            search_companies,
            search_jobs,
            get_company,
            propose_goal,
            propose_goal_order,
            propose_memory,
            propose_start_work,
            propose_project,
        )
    ]
