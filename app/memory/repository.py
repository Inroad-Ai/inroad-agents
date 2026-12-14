"""The only SQL for memory facts and episodes."""

from __future__ import annotations

import uuid

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.memory.models import Episode, MemoryFact


async def delete_for_user(db: AsyncSession, user_id: uuid.UUID) -> int:
    deleted = 0
    for model in (MemoryFact, Episode):
        result = await db.execute(delete(model).where(model.user_id == user_id))
        deleted += result.rowcount or 0  # type: ignore[attr-defined]
    return deleted
