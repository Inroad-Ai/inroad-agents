"""Ask threads untouched for 30 days are deleted with their chat history."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta

from sqlalchemy import select

from app.conversations.models import Conversation
from app.jobs import delete_old_conversations as job


async def test_threads_idle_for_30_days_go_with_their_history(db_session, monkeypatch):
    user = uuid.uuid4()
    old = Conversation(
        user_id=user, thread_id="thread-old-1", updated_at=datetime.now(UTC) - timedelta(days=31)
    )
    fresh = Conversation(user_id=user, thread_id="thread-fresh-1")
    db_session.add_all([old, fresh])
    await db_session.flush()
    deleted: list[str] = []

    @asynccontextmanager
    async def saver():
        yield object()

    async def delete_threads(checkpointer, thread_ids):
        deleted.extend(thread_ids)

    monkeypatch.setattr(job, "open_checkpointer", saver)
    monkeypatch.setattr(job, "delete_threads", delete_threads)

    assert await job.delete_old(db_session) == 1

    left = await db_session.scalars(
        select(Conversation.thread_id).where(Conversation.user_id == user)
    )
    assert list(left) == ["thread-fresh-1"] and deleted == ["thread-old-1"]
