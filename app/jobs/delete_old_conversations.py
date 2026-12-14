"""Cron: Ask threads nobody has touched for 30 days are deleted, with their
chat history in the checkpointer."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from arq.cron import CronJob, cron
from sqlalchemy.ext.asyncio import AsyncSession

from app.conversations import repository
from app.core.checkpointer import delete_threads, open_checkpointer
from app.core.database import async_session_factory

KEEP_FOR = timedelta(days=30)
JOB_ID = "agents-delete-old-conversations"


async def delete_old(db: AsyncSession) -> int:
    thread_ids = await repository.delete_idle(db, datetime.now(UTC) - KEEP_FOR)
    await db.commit()
    if thread_ids:
        # A history left behind by a failure here is never shown: a new thread
        # under the same id starts by clearing it (conversations router).
        async with open_checkpointer() as saver:
            await delete_threads(saver, thread_ids)
    return len(thread_ids)


async def delete_old_conversations(ctx: dict[str, Any]) -> int:
    async with async_session_factory() as db:
        return await delete_old(db)


def cron_job() -> CronJob:
    return cron(
        delete_old_conversations, hour={3}, minute={30}, unique=True, job_id=JOB_ID, timeout=600
    )
