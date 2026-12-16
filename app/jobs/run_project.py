"""The project runner on the worker, and the cron that picks running projects
up again after a restart (each step is safe to run twice)."""

from __future__ import annotations

import uuid
from typing import Any

from arq.cron import CronJob, cron
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import async_session_factory
from app.core.deps import build_tools
from app.projects import repository, service
from app.streaming.log import EventLog

JOB_ID = "agents-requeue-projects"


async def run_project_job(ctx: dict[str, Any], project_id: str, user_id: str) -> str:
    tools = build_tools()
    try:
        async with async_session_factory() as db:
            project = await repository.get(
                db, user_id=uuid.UUID(user_id), project_id=uuid.UUID(project_id)
            )
            if project is None:
                return "missing"
            outcome = "next"
            while outcome == "next":
                outcome = await service.advance(
                    db, EventLog(ctx["redis"]), ctx["redis"], tools.api, tools.sourcing, project
                )
            if outcome == "later":
                await service.enqueue(ctx["redis"], project, defer=service.RETRY_SECONDS)
            return outcome
    finally:
        await tools.aclose()


async def requeue_running(db: AsyncSession, arq: Any) -> int:
    rows = await repository.running(db)
    for project_id, user_id in rows:
        project = await repository.get(db, user_id=user_id, project_id=project_id)
        if project is not None:
            await service.enqueue(arq, project)
    return len(rows)


async def requeue_projects(ctx: dict[str, Any]) -> int:
    async with async_session_factory() as db:
        return await requeue_running(db, ctx["redis"])


def cron_job() -> CronJob:
    return cron(
        requeue_projects,
        minute=set(range(2, 60, 10)),
        run_at_startup=True,
        unique=True,
        job_id=JOB_ID,
        timeout=120,
    )
