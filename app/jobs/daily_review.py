from __future__ import annotations

import uuid
from functools import partial
from typing import Any

from app.agents.outreach_writer import agent as outreach_writer
from app.core.database import async_session_factory
from app.core.deps import build_tools
from app.llm.registry import resolve
from app.llm.roles import AgentRole
from app.reviews import service


async def daily_review_job(ctx: dict[str, Any], user_id: str, capability: str | None) -> list[str]:
    tools = build_tools(capability)
    person = uuid.UUID(user_id)
    choose = partial(resolve, person, AgentRole.WRITER, tools.keys)

    async def write(goal_id: str, person_id: str, sequence_index: int) -> Any:
        # Held: it is sent only if the person approves its card.
        return await outreach_writer.write(
            tools.api,
            choose,
            person,
            goal_id,
            person_id,
            sequence_index=sequence_index,
            hold=True,
        )

    try:
        async with async_session_factory() as db:
            return await service.review(
                db,
                ctx["redis"],
                tools.api,
                user_id=person,
                capability=capability,
                redis=ctx["redis"],
                write=write,
                sourcing=tools.sourcing,
            )
    finally:
        await tools.aclose()
