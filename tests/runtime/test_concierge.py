"""An Ask Inroad turn: the model calls a tool over our data, every call shows
as live events, the answer streams in, and the thread remembers the turn.
Approvals are taken once, and only by their owner."""

from __future__ import annotations

import uuid
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver

from app.agents.concierge.graph import build_graph
from app.agents.concierge.tools import TurnDeps, build_tools
from app.context.builder import ContextPack
from app.conversations import approvals
from app.streaming.emitter import Emitter
from tests.runtime.fakes import FakeApi, FakeSourcing


class ScriptedModel(BaseChatModel):
    script: list[AIMessage]
    seen: list[list[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedModel:  # type: ignore[override]
        return self

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        self.seen.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=self.script.pop(0))])


class _Tools:
    def __init__(self) -> None:
        self.sourcing = FakeSourcing()
        self.api = FakeApi(uuid.uuid4())


def _pack(user: uuid.UUID) -> ContextPack:
    return ContextPack(user_id=user, profile={}, goals=[], saved_domains=frozenset())


async def test_turn_calls_a_tool_streams_the_answer_and_remembers(db_session, redis, log):
    user = uuid.uuid4()
    model = ScriptedModel(
        script=[
            AIMessage(
                "",
                tool_calls=[{"name": "search_companies", "args": {"query": "fintech"}, "id": "c1"}],
            ),
            AIMessage("Fintechzz is in our data and hiring."),
            AIMessage("You asked about fintech before."),
        ]
    )
    emitter = Emitter(log, "turn:t1")
    deps = TurnDeps(
        user_id=user,
        db=db_session,
        redis=redis,
        tools=_Tools(),  # type: ignore[arg-type]
        pack=_pack(user),
        emitter=emitter,
    )
    graph = build_graph(model, build_tools(deps), InMemorySaver(), emitter, "system")
    config = {"configurable": {"thread_id": "thread-1"}, "recursion_limit": 16}

    await graph.ainvoke({"messages": [("user", "Find fintech companies")]}, config)

    events = await log.read_after("turn:t1", 0)
    types = [e.type for e in events]
    assert types[:3] == ["tool.started", "tool.completed", "block"]
    assert events[1].summary == "Found 1 companies"
    assert events[2].block["items"][0]["title"] == "Fintechzz"
    assert "".join(e.text for e in events if e.type == "message.delta") == (
        "Fintechzz is in our data and hiring."
    )

    await graph.ainvoke({"messages": [("user", "What did I ask?")]}, config)
    second_call = model.seen[-1]
    assert any("Find fintech companies" in str(m.content) for m in second_call)


async def test_propose_goal_emits_an_approval_card_and_changes_nothing(db_session, redis, log):
    user = uuid.uuid4()
    tools = _Tools()
    emitter = Emitter(log, "turn:t2")
    deps = TurnDeps(
        user_id=user,
        db=db_session,
        redis=redis,
        tools=tools,  # type: ignore[arg-type]
        pack=_pack(user),
        emitter=emitter,
    )
    propose = next(t for t in build_tools(deps) if t.name == "propose_goal")
    await propose.ainvoke({"journey": "founder", "title": "Find co-founders"})

    (card,) = [e for e in await log.read_after("turn:t2", 0) if e.type == "approval.required"]
    assert card.block["kind"] == "confirm"
    assert tools.api.created_goals == []
    taken = await approvals.take(redis, user_id=user, approval_id=card.approval_id)
    assert taken is not None and taken["kind"] == "create_goal"


async def test_approval_is_taken_once_and_only_by_its_owner(redis):
    owner = uuid.uuid4()
    approval_id = await approvals.create(redis, user_id=owner, kind="create_goal", payload={})
    assert await approvals.take(redis, user_id=uuid.uuid4(), approval_id=approval_id) is None
    assert await approvals.take(redis, user_id=owner, approval_id=approval_id) is not None
    assert await approvals.take(redis, user_id=owner, approval_id=approval_id) is None


def test_history_drops_a_tool_call_left_without_its_result():
    from langchain_core.messages import HumanMessage, ToolMessage

    from app.agents.concierge.graph import recent

    dangling = AIMessage("", tool_calls=[{"name": "x", "args": {}, "id": "c9"}])
    answered = AIMessage("", tool_calls=[{"name": "x", "args": {}, "id": "c1"}])
    kept = recent(
        [
            HumanMessage("a"),
            answered,
            ToolMessage("r", tool_call_id="c1"),
            AIMessage("done"),
            HumanMessage("b"),
            dangling,
            HumanMessage("c"),
        ]
    )
    assert dangling not in kept
    assert answered in kept


async def test_one_turn_at_a_time_per_thread(redis):
    from app.conversations.locks import thread_lock

    async with thread_lock(redis, "thread-1") as first:
        assert first
        async with thread_lock(redis, "thread-1") as second:
            assert not second
    async with thread_lock(redis, "thread-1") as again:
        assert again


def test_a_rejected_key_is_its_own_error_code():
    from app.connectors.base import ConnectorUnavailable
    from app.conversations.service import error_code_for

    assert error_code_for(ConnectorUnavailable("x", status=409)) == "llm_user_key_rejected"
    assert error_code_for(RuntimeError("x")) == "turn_failed"


async def test_an_approved_founder_goal_is_created_without_a_made_up_intent():
    # inroad-api's founder intent needs typed customer types with signals; a
    # chat line can't fill those, so the founder finishes them on the product page.
    from app.conversations.service import _carry_out
    from tests.runtime.fakes import FakeApi

    class _Connectors:
        api = FakeApi(uuid.uuid4())

    connectors = _Connectors()
    note = await _carry_out(
        None,
        None,
        None,
        connectors,
        uuid.uuid4(),
        "create_goal",
        {"journey": "founder", "title": "Find clinics", "details": "dental clinics in Lahore"},
        True,
    )
    assert connectors.api.created_goals == [
        {"journey": "founder", "title": "Find clinics", "intent": {}}
    ]
    assert "product" in note.lower()


async def test_outreach_requests_become_a_project_the_person_approves(db_session, redis, log):
    from app.conversations.service import _carry_out
    from app.streaming.emitter import Emitter as _Emitter

    user = uuid.uuid4()
    tools = _Tools()
    goal_id = str(tools.api.goal_id)
    pack = ContextPack(
        user_id=user,
        profile={},
        goals=[
            {"id": goal_id, "journey": "job_seeker", "title": "Backend job", "status": "active"}
        ],
        saved_domains=frozenset(),
    )
    emitter = Emitter(log, "turn:p1")
    deps = TurnDeps(
        user_id=user,
        db=db_session,
        redis=redis,
        tools=tools,
        pack=pack,
        emitter=emitter,  # type: ignore[arg-type]
    )
    propose = next(t for t in build_tools(deps) if t.name == "propose_project")
    await propose.ainvoke(
        {"goal_id": goal_id, "request": "Find 5 fintech companies and draft outreach"}
    )

    (card,) = [e for e in await log.read_after("turn:p1", 0) if e.type == "approval.required"]
    taken = await approvals.take(redis, user_id=user, approval_id=card.approval_id)
    assert taken is not None and taken["kind"] == "start_project"

    class _Arq:
        jobs: list[str] = []

        async def enqueue_job(self, name: str, *args: Any, **kwargs: Any) -> None:
            self.jobs.append(name)

    state = type("S", (), {"arq": _Arq(), "redis": redis})()
    note = await _carry_out(
        db_session,
        state,
        _Emitter(log, "turn:p2"),
        tools,
        user,
        "start_project",
        taken["payload"],
        True,
        "cap",
    )

    blocks = [e.block for e in await log.read_after("turn:p2", 0) if e.type == "block"]
    assert blocks[0]["kind"] == "project" and blocks[0]["name"].startswith("Find 5 fintech")
    assert state.arq.jobs == ["run_project_job"] and "Review" in note
