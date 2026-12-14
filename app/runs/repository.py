"""The only SQL for plans, missions and artifacts."""

from __future__ import annotations

import uuid

from sqlalchemy import delete, func, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.runs.models import Artifact, Mission, Plan


async def delete_for_user(db: AsyncSession, user_id: uuid.UUID) -> int:
    deleted = 0
    for model in (Artifact, Mission, Plan):
        result = await db.execute(delete(model).where(model.user_id == user_id))
        deleted += result.rowcount or 0  # type: ignore[attr-defined]
    return deleted


async def expire_running_plans(db: AsyncSession) -> int:
    """Fails running plans whose lease passed (by the database clock, one clock
    for every worker), and their running missions. Returns how many plans."""
    expired = (
        await db.scalars(
            update(Plan)
            .where(Plan.status == "running", Plan.lease_expires_at < func.clock_timestamp())
            .values(status="failed", error_code="abandoned", finished_at=func.clock_timestamp())
            .returning(Plan.id)
        )
    ).all()
    if expired:
        await db.execute(
            update(Mission)
            .where(Mission.plan_id.in_(expired), Mission.status == "running")
            .values(status="failed", error_code="abandoned", finished_at=func.clock_timestamp())
        )
    return len(expired)
