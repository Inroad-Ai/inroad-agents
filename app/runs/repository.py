"""The only SQL for plans, missions and artifacts."""

from __future__ import annotations

import uuid

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.runs.models import Artifact, Mission, Plan


async def delete_for_user(db: AsyncSession, user_id: uuid.UUID) -> int:
    deleted = 0
    for model in (Artifact, Mission, Plan):
        result = await db.execute(delete(model).where(model.user_id == user_id))
        deleted += result.rowcount or 0  # type: ignore[attr-defined]
    return deleted
