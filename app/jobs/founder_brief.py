from __future__ import annotations

import uuid
from typing import Any

from app.agents.market_mapper import agent as market_mapper
from app.core.deps import build_tools
from app.founder_brief import service
from app.llm.registry import resolve
from app.llm.roles import AgentRole
from app.observability.recorder import JobSpec, observed_job


@observed_job(
    "founder_brief",
    lambda a: JobSpec(
        user_id=uuid.UUID(a["user_id"]),
        thread_kind="founder_brief",
        thread_id=a["job_id"],
        input={"goal_id": a["goal_id"]},
        goal_id=a["goal_id"],
    ),
)
async def founder_brief_job(
    ctx: dict[str, Any], job_id: str, user_id: str, goal_id: str, capability: str | None
) -> None:
    tools = build_tools(capability)
    person = uuid.UUID(user_id)

    async def write(data: dict[str, Any]) -> Any:
        choice = await resolve(person, AgentRole.READER, tools.keys)
        return await market_mapper.map_market(choice, data)

    try:
        await service.run(
            ctx["redis"],
            tools.api,
            tools.sourcing,
            write,
            job_id=job_id,
            user_id=person,
            goal_id=uuid.UUID(goal_id),
        )
    finally:
        await tools.aclose()
