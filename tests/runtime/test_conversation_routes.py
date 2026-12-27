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

    async def no_history(checkpointer, thread_ids):
        return None

    monkeypatch.setattr(conversations_router.service, "run_turn", fake_turn)
    monkeypatch.setattr(conversations_router, "delete_threads", no_history)
    app.state.event_log, app.state.checkpointer = log, object()
    user = uuid.uuid4()
    response = await api_client.post(
        "/v1/conversations/thread-cap-1/messages",
        json={
            "user_id": str(user),
            "text": "hi",
            "capability": "cap-123",
            "files": [{"id": str(user), "name": "a.txt", "kind": "document", "text": "Hello"}],
        },
    )
    assert response.status_code == 200
    assert seen["capability"] == "cap-123"
    (file,) = seen["files"]  # type: ignore[misc]
    assert (file["id"], file["text"], file["sheets"]) == (str(user), "Hello", [])


async def test_open_a_thread_shows_its_messages_without_tool_traffic(api_client, db_session):
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    from langgraph.checkpoint.memory import InMemorySaver

    from app.conversations.service import build_graph_for_notes

    owner = uuid.uuid4()
    db_session.add(Conversation(user_id=owner, thread_id="thread-history", title="Fintech"))
    await db_session.flush()
    saver = InMemorySaver()
    app.state.checkpointer = saver
    graph = build_graph_for_notes(type("S", (), {"checkpointer": saver})())
    await graph.aupdate_state(
        {"configurable": {"thread_id": "thread-history"}},
        {
            "messages": [
                HumanMessage("Find fintech companies", additional_kwargs={"files": ["list.csv"]}),
                AIMessage("", tool_calls=[{"name": "search_companies", "args": {}, "id": "c1"}]),
                ToolMessage("[...]", tool_call_id="c1"),
                AIMessage("Here are three."),
            ]
        },
    )

    response = await api_client.get(
        "/v1/conversations/thread-history/messages", params={"user_id": str(owner)}
    )
    assert response.json() == {
        "items": [
            {
                "role": "user",
                "text": "Find fintech companies",
                "cards": [],
                "files": ["list.csv"],
            },
            {"role": "assistant", "text": "Here are three.", "cards": [], "files": []},
        ]
    }
    stranger = await api_client.get(
        "/v1/conversations/thread-history/messages", params={"user_id": str(uuid.uuid4())}
    )
    assert stranger.status_code == 404


async def test_delete_a_thread_only_for_its_owner(api_client, db_session, monkeypatch, redis):
    from app.conversations import router as conversations_router

    deleted: list[list[str]] = []

    async def delete_threads(checkpointer, thread_ids):
        deleted.append(list(thread_ids))

    monkeypatch.setattr(conversations_router, "delete_threads", delete_threads)
    app.state.checkpointer, app.state.redis = object(), redis
    owner = uuid.uuid4()
    db_session.add(Conversation(user_id=owner, thread_id="thread-delete", title="x"))
    await db_session.flush()

    other = await api_client.delete(
        "/v1/conversations/thread-delete", params={"user_id": str(uuid.uuid4())}
    )
    assert other.status_code == 404
    mine = await api_client.delete(
        "/v1/conversations/thread-delete", params={"user_id": str(owner)}
    )
    assert mine.status_code == 204 and deleted == [["thread-delete"]]


async def test_a_new_thread_never_inherits_history_left_under_its_id(
    api_client, db_session, log, monkeypatch
):
    from app.conversations import router as conversations_router

    cleared: list[list[str]] = []

    async def delete_threads(checkpointer, thread_ids):
        cleared.append(list(thread_ids))

    async def fake_turn(state, **kwargs):
        await log.append(
            service.stream_key(kwargs["thread_id"], kwargs["turn_id"]), TurnCompleted(usage={})
        )

    monkeypatch.setattr(conversations_router, "delete_threads", delete_threads)
    monkeypatch.setattr(conversations_router.service, "run_turn", fake_turn)
    app.state.event_log, app.state.checkpointer = log, object()
    user = uuid.uuid4()
    body = {"user_id": str(user), "text": "hi"}

    await api_client.post("/v1/conversations/thread-reused/messages", json=body)
    await api_client.post("/v1/conversations/thread-reused/messages", json=body)

    assert cleared == [["thread-reused"]]  # only when the row was created


async def test_a_thread_is_not_deleted_while_a_turn_runs(api_client, db_session, redis):
    from app.conversations.locks import thread_lock

    owner = uuid.uuid4()
    db_session.add(Conversation(user_id=owner, thread_id="thread-busy1", title="x"))
    await db_session.flush()
    app.state.redis, app.state.checkpointer = redis, object()
    async with thread_lock(redis, "thread-busy1"):
        response = await api_client.delete(
            "/v1/conversations/thread-busy1", params={"user_id": str(owner)}
        )
    assert response.status_code == 409
