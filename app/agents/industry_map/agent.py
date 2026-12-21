"""An industry map for an explore goal, the same one the Explore page reads:
made once a day for a person and an industry."""

from __future__ import annotations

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


async def _run(ctx: MissionContext, brief: Brief, inputs: list[dict[str, Any]]) -> MissionResult:
    if ctx.redis is None:
        return MissionResult(items=[], summary="Cannot make the map here", failed=True)
    industry = " ".join(brief.industry.split())
    job_id = service.job_id_for(ctx.user_id, industry, datetime.now(UTC).date())
    found = await service.read(ctx.redis, job_id=job_id, user_id=ctx.user_id)
    if found is None or found["status"] != "done":

        async def write(data: dict[str, Any]) -> str:
            choice = await resolve(ctx.user_id, AgentRole.READER, ctx.keys)
            return await industry_mapper.primer(choice, data)

        await service.queued(ctx.redis, job_id=job_id, user_id=ctx.user_id)
        await service.run(
            ctx.redis,
            ctx.sourcing,
            write,
            job_id=job_id,
            user_id=ctx.user_id,
            industry=industry,
        )
        found = await service.read(ctx.redis, job_id=job_id, user_id=ctx.user_id)
    if not found or found["status"] != "done":
        return MissionResult(items=[], summary="Could not make the map", failed=True)
    result = found["result"]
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
