from __future__ import annotations

import uuid
from typing import Any

from app.agents.resume_tailor import agent as resume_tailor
from app.core.deps import build_tools
from app.llm.registry import resolve
from app.llm.roles import AgentRole
from app.observability.recorder import JobSpec, observed_job
from app.tailor import service


@observed_job(
    "resume_tailor",
    lambda a: JobSpec(
        user_id=uuid.UUID(a["user_id"]),
        thread_kind="resume_tailor",
        thread_id=a["job_id"],
        input={k: a[k] for k in ("goal_id", "company_id", "role")},
        goal_id=a["goal_id"],
    ),
)
async def tailor_job(
    ctx: dict[str, Any],
    job_id: str,
    user_id: str,
    goal_id: str,
    company_id: str,
    role: str | None,
    capability: str | None,
) -> None:
    tools = build_tools(capability)
    person = uuid.UUID(user_id)

    async def write(data: dict[str, Any]) -> Any:
        choice = await resolve(person, AgentRole.WRITER, tools.keys)
        return await resume_tailor.draft(choice, data)

    try:
        await service.run(
            ctx["redis"],
            tools.api,
            write,
            job_id=job_id,
            user_id=person,
            goal_id=uuid.UUID(goal_id),
            company_id=uuid.UUID(company_id),
            role=role,
        )
    finally:
        await tools.aclose()
