"""An industry map for an explore goal, the same one the Explore page reads:
made once a day for a person and an industry."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from app.agents.industry_mapper import agent as industry_mapper
from app.catalog.base import MissionContext, MissionResult, SubAgent
from app.industry import service
from app.llm.registry import resolve
from app.llm.roles import AgentRole


class Brief(BaseModel):
    industry: str = Field(min_length=2, max_length=80)


async def mapped(
    redis: Any, sourcing: Any, keys: Any, user_id: uuid.UUID, industry: str
) -> tuple[str, dict[str, Any] | None]:
    """(job id, map): today's map of the industry, made now if there is none."""
    industry = " ".join(industry.split())
    job_id = service.job_id_for(user_id, industry, datetime.now(UTC).date())
    found = await service.read(redis, job_id=job_id, user_id=user_id)
    if found is None or found["status"] != "done":

        async def write(data: dict[str, Any]) -> str:
            choice = await resolve(user_id, AgentRole.READER, keys)
            return await industry_mapper.primer(choice, data)

        await service.queued(redis, job_id=job_id, user_id=user_id)
        await service.run(redis, sourcing, write, job_id=job_id, user_id=user_id, industry=industry)
        found = await service.read(redis, job_id=job_id, user_id=user_id)
    return job_id, found["result"] if found and found["status"] == "done" else None


async def _run(ctx: MissionContext, brief: Brief, inputs: list[dict[str, Any]]) -> MissionResult:
    if ctx.redis is None:
        return MissionResult(items=[], summary="Cannot make the map here", failed=True)
    job_id, result = await mapped(ctx.redis, ctx.sourcing, ctx.keys, ctx.user_id, brief.industry)
    if result is None:
        return MissionResult(items=[], summary="Could not make the map", failed=True)
    return MissionResult(
        items=[],
        summary=f"{len(result['companies'])} companies and {len(result['roles'])} roles mapped",
        extra={"job_id": job_id},
    )


AGENT = SubAgent(
    name="industry_map",
    label="Mapping the industry",
    description="An explore goal only: companies, roles and funding in the industry.",
    brief_model=Brief,
    run=_run,
)
