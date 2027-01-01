from __future__ import annotations

import uuid
from typing import Any

from app.core.database import async_session_factory
from app.runs import service
from app.streaming.log import EventLog


async def run_plan_job(
    ctx: dict[str, Any],
    plan_id: str,
    user_id: str,
    capability: str | None = None,
    request: str | None = None,
    parent_thread_id: str | None = None,
) -> str:
    async with async_session_factory() as db:
        return await service.execute(
            db,
            EventLog(ctx["redis"]),
            plan_id=uuid.UUID(plan_id),
            user_id=uuid.UUID(user_id),
            capability=capability,
            request=request,
            parent_thread_id=parent_thread_id,
        )
