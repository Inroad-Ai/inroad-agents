from __future__ import annotations

import uuid
from typing import Any

from app.agents.industry_mapper import agent as industry_mapper
from app.core.deps import build_tools
from app.industry import service
from app.llm.registry import resolve
from app.llm.roles import AgentRole
from app.observability.recorder import JobSpec, observed_job


@observed_job(
    "industry_map",
    lambda a: JobSpec(
        user_id=uuid.UUID(a["user_id"]),
        thread_kind="industry_map",
        thread_id=a["job_id"],
        input={"industry": a["industry"]},
    ),
)
async def industry_job(
    ctx: dict[str, Any], job_id: str, user_id: str, industry: str, capability: str | None
) -> None:
    tools = build_tools(capability)
    person = uuid.UUID(user_id)

    async def write(data: dict[str, Any]) -> str:
        choice = await resolve(person, AgentRole.READER, tools.keys)
        return await industry_mapper.primer(choice, data)

    try:
        await service.run(
            ctx["redis"], tools.sourcing, write, job_id=job_id, user_id=person, industry=industry
        )
    finally:
        await tools.aclose()
