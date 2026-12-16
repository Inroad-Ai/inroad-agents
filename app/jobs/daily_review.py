from __future__ import annotations

import uuid
from typing import Any

from app.agents.message_writer import agent as message_writer
from app.core.database import async_session_factory
from app.core.deps import build_tools
from app.llm.registry import resolve
from app.llm.roles import AgentRole
from app.reviews import service


async def daily_review_job(ctx: dict[str, Any], user_id: str, capability: str | None) -> list[str]:
    tools = build_tools(capability)
    person = uuid.UUID(user_id)

    async def write(**kwargs: Any) -> Any:
        choice = await resolve(person, AgentRole.WRITER, tools.keys)
        return await message_writer.write(choice, **kwargs)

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
