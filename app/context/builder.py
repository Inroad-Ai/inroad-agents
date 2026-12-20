"""The ContextPack: what every agent may know about the person for one run or
turn, read fresh each time (so a missed goal event only delays a re-plan).
Goals in priority order, the minimal profile, saved domains, and confirmed
memory facts. Private facts are kept apart so writers never see them."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.connectors.inroad_api.tools import InroadApi
from app.memory import service as memory_service


@dataclass
class ContextPack:
    user_id: uuid.UUID
    profile: dict[str, Any]
    goals: list[dict[str, Any]]
    saved_domains: frozenset[str]
    facts: list[dict[str, Any]] = field(default_factory=list)
    private_facts: list[dict[str, Any]] = field(default_factory=list)
    # How ready a job seeker's profile is (score, level, up to 3 asks); None otherwise.
    readiness: dict[str, Any] | None = None

    def goal(self, goal_id: uuid.UUID | str | None) -> dict[str, Any] | None:
        return next((g for g in self.goals if str(g["id"]) == str(goal_id)), None)

    def active_goals(self) -> list[dict[str, Any]]:
        return [g for g in self.goals if g.get("status") == "active"]


async def build(db: AsyncSession, api: InroadApi, user_id: uuid.UUID) -> ContextPack:
    data = await api.context(user_id)
    facts = await memory_service.recall(db, user_id=user_id)
    return ContextPack(
        user_id=user_id,
        profile=data.get("profile") or {},
        goals=sorted(data.get("goals", []), key=lambda g: (g.get("priority", 0), str(g["id"]))),
        saved_domains=frozenset(c["domain"].lower() for c in data.get("saved_companies", [])),
        facts=[f for f in facts if f["section"] != "private"],
        private_facts=[f for f in facts if f["section"] == "private"],
        readiness=data.get("readiness"),
    )
