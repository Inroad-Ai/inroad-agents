from __future__ import annotations

import uuid
from functools import partial
from typing import Any

from app.agents.outreach_writer import agent as outreach_writer
from app.core.deps import build_tools
from app.llm.registry import resolve
from app.llm.roles import AgentRole
from app.outreach import service


async def outreach_job(
    ctx: dict[str, Any],
    run_id: str,
    user_id: str,
    goal_id: str,
    person_id: str,
    sequence_index: int,
    angle: str,
    hold: bool,
    capability: str | None,
) -> None:
    tools = build_tools(capability)
    person = uuid.UUID(user_id)
    choose = partial(resolve, person, AgentRole.WRITER, tools.keys)
    try:
        await service.draft(
            tools.api,
            partial(outreach_writer.write, tools.api, choose),
            run_id=uuid.UUID(run_id),
            user_id=person,
            goal_id=goal_id,
            person_id=person_id,
            sequence_index=sequence_index,
            angle=angle,
            hold=hold,
        )
    finally:
        await tools.aclose()
