"""The only SQL for projects. Every query filters by user_id, except the
recovery job's read of running projects."""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.projects.models import Project


async def create(db: AsyncSession, **values: Any) -> Project:
    project = Project(**values)
    db.add(project)
    await db.flush()
    await db.refresh(project)
    return project


async def get(db: AsyncSession, *, user_id: uuid.UUID, project_id: uuid.UUID) -> Project | None:
    return await db.scalar(
        select(Project).where(Project.user_id == user_id, Project.id == project_id)
    )


async def list_for_user(db: AsyncSession, *, user_id: uuid.UUID, limit: int = 50) -> list[Project]:
    rows = await db.scalars(
        select(Project)
        .where(Project.user_id == user_id)
        .order_by(Project.created_at.desc())
        .limit(limit)
    )
    return list(rows)


async def running(db: AsyncSession, limit: int = 200) -> list[tuple[uuid.UUID, uuid.UUID]]:
    """(project, user) of every running project: for the recovery job only."""
    rows = await db.execute(
        select(Project.id, Project.user_id).where(Project.status == "running").limit(limit)
    )
    return [(p, u) for p, u in rows.all()]


async def delete_for_user(db: AsyncSession, user_id: uuid.UUID) -> int:
    result = await db.execute(delete(Project).where(Project.user_id == user_id))
    return result.rowcount or 0  # type: ignore[attr-defined]


async def reload(db: AsyncSession, project: Project) -> Project | None:
    """The project as stored now, or None once deleted (the user was erased)."""
    return await db.scalar(
        select(Project)
        .where(Project.user_id == project.user_id, Project.id == project.id)
        .execution_options(populate_existing=True)
    )


async def ids_for_user(db: AsyncSession, user_id: uuid.UUID) -> list[uuid.UUID]:
    return list(await db.scalars(select(Project.id).where(Project.user_id == user_id)))
