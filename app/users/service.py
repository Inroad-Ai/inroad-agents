"""Erasing a user: their chat checkpoints, then every row in every agents table."""

from __future__ import annotations

import uuid
from typing import Any

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from sqlalchemy.ext.asyncio import AsyncSession

from app.conversations import repository as conversations_repository
from app.core.checkpointer import delete_threads
from app.events import repository as events_repository
from app.memory import repository as memory_repository
from app.observability import repository as observability_repository
from app.projects import repository as projects_repository
from app.projects import service as projects_service
from app.runs import repository as runs_repository


async def erase(
    db: AsyncSession, saver: AsyncPostgresSaver, user_id: uuid.UUID, redis: Any = None
) -> None:
    # Their record in LangSmith goes first: if LangSmith cannot be reached nothing else is
    # deleted, and the caller tries again.
    await observability_repository.delete_for_user(user_id)
    # Checkpoint tables have no user_id; the conversation rows are the only
    # link to them. Checkpoints go first, so a failure leaves the rows for a
    # retry instead of orphaning chat history. Deleting a missing thread is a no-op.
    thread_ids = await conversations_repository.thread_ids_for_user(db, user_id)
    await delete_threads(saver, thread_ids)
    if redis is not None:
        # Their projects' stored capabilities go too; a job still running finds no project.
        await projects_service.forget_capabilities(
            redis, await projects_repository.ids_for_user(db, user_id)
        )
    await runs_repository.delete_for_user(db, user_id)
    await projects_repository.delete_for_user(db, user_id)
    await memory_repository.delete_for_user(db, user_id)
    await events_repository.delete_for_user(db, user_id)
    await conversations_repository.delete_for_user(db, user_id)
    await db.commit()
