from __future__ import annotations

import uuid
from typing import Any

from app.core.database import async_session_factory
from app.core.deps import build_tools
from app.reviews import service


async def daily_review_job(ctx: dict[str, Any], user_id: str, capability: str | None) -> list[str]:
    tools = build_tools(capability)
    try:
        async with async_session_factory() as db:
            return await service.review(
                db, ctx["redis"], tools.api, user_id=uuid.UUID(user_id), capability=capability
            )
    finally:
        await tools.aclose()
