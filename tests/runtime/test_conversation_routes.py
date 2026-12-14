"""Replaying a turn: only a turn of a thread the user owns, never another
thread's turn, even with its id."""

from __future__ import annotations

import uuid

from app.conversations import service
from app.conversations.models import Conversation
from app.main import app
from app.streaming.events import TurnCompleted


async def test_replay_refuses_a_turn_from_another_thread(api_client, db_session, log):
    owner, other = uuid.uuid4(), uuid.uuid4()
    db_session.add_all(
        [
            Conversation(user_id=owner, thread_id="thread-owner"),
            Conversation(user_id=other, thread_id="thread-other"),
        ]
    )
    await db_session.flush()
    app.state.event_log = log
    await log.append(service.stream_key("thread-other", "turn-secret"), TurnCompleted(usage={}))

    response = await api_client.get(
        "/v1/conversations/thread-owner/turns/turn-secret/events", params={"user_id": str(owner)}
    )
    assert response.status_code == 404


async def test_replay_streams_own_turn(api_client, db_session, log):
    owner = uuid.uuid4()
    db_session.add(Conversation(user_id=owner, thread_id="thread-mine"))
    await db_session.flush()
    app.state.event_log = log
    await log.append(service.stream_key("thread-mine", "turn-mine"), TurnCompleted(usage={}))

    response = await api_client.get(
        "/v1/conversations/thread-mine/turns/turn-mine/events", params={"user_id": str(owner)}
    )
    assert response.status_code == 200
    assert '"turn.completed"' in response.text


async def test_send_message_passes_the_capability_to_the_turn(
    api_client, db_session, log, monkeypatch
):
    from app.conversations import router as conversations_router

    seen: dict[str, object] = {}

    async def fake_turn(state, **kwargs):
        seen.update(kwargs)
        await log.append(
            service.stream_key(kwargs["thread_id"], kwargs["turn_id"]), TurnCompleted(usage={})
        )

    monkeypatch.setattr(conversations_router.service, "run_turn", fake_turn)
    app.state.event_log = log
    user = uuid.uuid4()
    response = await api_client.post(
        "/v1/conversations/thread-cap-1/messages",
        json={"user_id": str(user), "text": "hi", "capability": "cap-123"},
    )
    assert response.status_code == 200
    assert seen["capability"] == "cap-123"
