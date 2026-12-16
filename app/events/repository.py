"""The only SQL for goal events."""

from __future__ import annotations

import uuid

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.events.models import GoalEvent


async def delete_for_user(db: AsyncSession, user_id: uuid.UUID) -> int:
    result = await db.execute(delete(GoalEvent).where(GoalEvent.user_id == user_id))
    return result.rowcount or 0  # type: ignore[attr-defined]
