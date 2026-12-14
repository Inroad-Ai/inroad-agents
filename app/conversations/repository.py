"""The only SQL for Ask Inroad threads."""

from __future__ import annotations

import uuid

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.conversations.models import Conversation


async def thread_ids_for_user(db: AsyncSession, user_id: uuid.UUID) -> list[str]:
    rows = await db.scalars(select(Conversation.thread_id).where(Conversation.user_id == user_id))
    return list(rows)


async def delete_for_user(db: AsyncSession, user_id: uuid.UUID) -> int:
    result = await db.execute(delete(Conversation).where(Conversation.user_id == user_id))
    return result.rowcount or 0  # type: ignore[attr-defined]
