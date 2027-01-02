"""DELETE /v1/users/{id}: every row of that user in every table, and the
checkpoints of their Ask threads, are gone; nobody else's are touched."""

from __future__ import annotations

import uuid
from collections.abc import AsyncGenerator

import pytest
import pytest_asyncio
from langgraph.checkpoint.base import empty_checkpoint
from sqlalchemy import func, select

from app.conversations.models import Conversation, ConversationFile
from app.core.checkpointer import delete_threads, get_checkpointer, open_checkpointer
from app.core.security.service_auth import get_service_auth
from app.events.models import GoalEvent
from app.main import app
from app.memory.models import Episode, MemoryFact
from app.projects.models import Project
from app.runs.models import Artifact, Mission, Plan
from tests.observability.conftest import langsmith
from tests.support.service_tokens import Issuer, bearer

__all__ = ["langsmith"]

TABLES = (
    Plan,
    Mission,
    Artifact,
    MemoryFact,
    Episode,
    GoalEvent,
    Conversation,
    ConversationFile,
    Project,
)
STRANGER = Issuer("inroad-web", "k-web")


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}


@pytest_asyncio.fixture
async def saver(test_database_url) -> AsyncGenerator:
    async with open_checkpointer(test_database_url) as opened:
        app.dependency_overrides[get_checkpointer] = lambda: opened
        yield opened


async def _seed(db, user_id: uuid.UUID, thread_id: str) -> None:
    plan = Plan(user_id=user_id, trigger="test")
    conversation = Conversation(user_id=user_id, thread_id=thread_id)
    db.add_all([plan, conversation])
    await db.flush()
    db.add_all(
        [
            Mission(user_id=user_id, plan_id=plan.id, agent="company_scout"),
            Artifact(user_id=user_id, plan_id=plan.id, kind="company", produced_by="test"),
            MemoryFact(
                user_id=user_id, section="work", key="role", value="engineer", source_kind="chat"
            ),
            Episode(user_id=user_id, summary="tried"),
            GoalEvent(user_id=user_id, goal_id=uuid.uuid4(), kind="created"),
            ConversationFile(
                user_id=user_id,
                conversation_id=conversation.id,
                upload_id=uuid.uuid4(),
                position=1,
                name="lease.txt",
                kind="document",
                text="rent",
            ),
            Project(
                user_id=user_id, goal_id=uuid.uuid4(), name="p", request="r", journey="job_seeker"
            ),
        ]
    )
    await db.flush()


async def _counts(db, user_id: uuid.UUID) -> list[int]:
    return [
        await db.scalar(select(func.count()).select_from(t).where(t.user_id == user_id))
        for t in TABLES
    ]


async def test_without_keys_is_503(api_client):
    app.dependency_overrides[get_service_auth] = lambda: None
    response = await api_client.delete(f"/v1/users/{uuid.uuid4()}")
    assert (response.status_code, response.json()["error"]["code"]) == (
        503,
        "service_auth_unavailable",
    )


async def test_wrong_scope_is_insufficient_scope(api_client):
    response = await api_client.delete(f"/v1/users/{uuid.uuid4()}", headers=bearer("plans:read"))
    assert response.json()["error"]["code"] == "insufficient_scope"


async def test_untrusted_issuer_is_401(api_client):
    response = await api_client.delete(f"/v1/users/{uuid.uuid4()}", headers=bearer(issuer=STRANGER))
    assert response.status_code == 401


async def test_erases_only_that_user(api_client, db_session, saver):
    gone, kept = uuid.uuid4(), uuid.uuid4()
    gone_thread, kept_thread = f"t-{gone}", f"t-{kept}"
    await _seed(db_session, gone, gone_thread)
    await _seed(db_session, kept, kept_thread)
    for thread in (gone_thread, kept_thread):
        await saver.aput(_config(thread), empty_checkpoint(), {}, {})
    try:
        response = await api_client.delete(f"/v1/users/{gone}")

        assert response.status_code == 204
        assert await _counts(db_session, gone) == [0] * len(TABLES)
        assert await _counts(db_session, kept) == [1] * len(TABLES)
        assert await saver.aget_tuple(_config(gone_thread)) is None
        assert await saver.aget_tuple(_config(kept_thread)) is not None
    finally:
        await delete_threads(saver, [gone_thread, kept_thread])


async def test_erasing_unknown_user_is_204(api_client, saver):
    response = await api_client.delete(f"/v1/users/{uuid.uuid4()}")
    assert response.status_code == 204


class _FailingSaver:
    async def adelete_thread(self, thread_id: str) -> None:
        raise OSError("checkpoint store down")


async def test_failed_checkpoint_delete_keeps_rows_for_retry(db_session):
    from app.users import service

    user = uuid.uuid4()
    await _seed(db_session, user, f"t-{user}")
    with pytest.raises(OSError):
        await service.erase(db_session, _FailingSaver(), user)  # type: ignore[arg-type]
    assert await _counts(db_session, user) == [1] * len(TABLES)


async def test_their_agent_record_is_deleted_from_langsmith_first(
    db_session, saver, langsmith, monkeypatch
):
    from app.core.errors import AppError
    from app.observability.recorder import JobSpec, job
    from app.observability.writer import writer
    from app.users import service

    gone, kept = uuid.uuid4(), uuid.uuid4()
    for user in (gone, kept):
        await _seed(db_session, user, f"t-{user}")
        async with job("chat_turn", JobSpec(user_id=user)):
            pass
    await writer.flush()

    langsmith.fail = ConnectionError("down")
    with pytest.raises(AppError):
        await service.erase(db_session, saver, gone)
    assert await _counts(db_session, gone) == [1] * len(TABLES)  # kept for the next try

    langsmith.fail = None
    await service.erase(db_session, saver, gone)
    assert await _counts(db_session, gone) == [0] * len(TABLES)
    assert {langsmith.of(r)["user_id"] for r in langsmith.stored.values()} == {str(kept)}
