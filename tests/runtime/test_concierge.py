"""An Ask IntroLee turn: the model calls a tool over our data, every call shows
as live events, the answer streams in, and the thread remembers the turn.
Approvals are taken once, and only by their owner."""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import ValidationError

from app.agents.concierge.graph import build_graph
from app.agents.concierge.tools import TurnDeps, build_tools
from app.connectors.base import ConnectorUnavailable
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


@pytest.mark.parametrize(
    ("code", "said"),
    [("goal_limit_reached", "pause"), ("goal_duplicate", "already have a goal like")],
)
async def test_a_goal_inroad_api_refuses_is_explained_not_an_error(code, said):
    from app.conversations.service import _carry_out
    from tests.runtime.fakes import FakeApi

    class _Refusing(FakeApi):
        async def create_goal(self, user_id, **kwargs):
            raise ConnectorUnavailable("x", status=409, code=code)

    class _Connectors:
        api = _Refusing(uuid.uuid4())

    note = await _carry_out(
        None,
        None,
        None,
        _Connectors(),
        uuid.uuid4(),
        "create_goal",
        {"journey": "general", "title": "Museum shops", "intent": {"what": "Museum shops"}},
        True,
    )

    assert said in note.lower()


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


def _deps(db_session, redis, log, tools, pack, turn: str) -> TurnDeps:
    return TurnDeps(
        user_id=pack.user_id,
        db=db_session,
        redis=redis,
        tools=tools,  # type: ignore[arg-type]
        pack=pack,
        emitter=Emitter(log, turn),
    )


def _goal_pack(user: uuid.UUID, goal_id: str, profile: dict | None = None) -> ContextPack:
    goals = [{"id": goal_id, "journey": "job_seeker", "title": "Backend job", "status": "active"}]
    return ContextPack(user_id=user, profile=profile or {}, goals=goals, saved_domains=frozenset())


async def _card(log, redis, user, turn: str) -> dict:
    (card,) = [e for e in await log.read_after(turn, 0) if e.type == "approval.required"]
    taken = await approvals.take(redis, user_id=user, approval_id=card.approval_id)
    assert taken is not None
    return {"title": card.block["title"], **taken}


async def test_changing_a_goal_proposes_an_update_not_a_second_goal(db_session, redis, log):
    user, tools = uuid.uuid4(), _Tools()
    goal_id = str(tools.api.goal_id)
    deps = _deps(db_session, redis, log, tools, _goal_pack(user, goal_id), "turn:u1")
    propose = next(t for t in build_tools(deps) if t.name == "propose_goal_update")

    await propose.ainvoke(
        {"goal_id": goal_id, "title": "DevOps engineer", "target_roles": ["DevOps Engineer"]}
    )

    card = await _card(log, redis, user, "turn:u1")
    assert card["kind"] == "update_goal"
    assert card["payload"] == {
        "goal_id": goal_id,
        "title": "DevOps engineer",
        "target_roles": ["DevOps Engineer"],
    }
    assert "Backend job" in card["title"] and "DevOps engineer" in card["title"]
    assert tools.api.created_goals == [] and tools.api.updated_goals == []


async def test_a_roles_only_change_says_what_changes(db_session, redis, log):
    user, tools = uuid.uuid4(), _Tools()
    goal_id = str(tools.api.goal_id)
    deps = _deps(db_session, redis, log, tools, _goal_pack(user, goal_id), "turn:r1")
    propose = next(t for t in build_tools(deps) if t.name == "propose_goal_update")

    await propose.ainvoke({"goal_id": goal_id, "target_roles": ["Concept Artist"]})

    card = await _card(log, redis, user, "turn:r1")
    assert card["title"] == 'Change the roles "Backend job" looks for'


async def test_a_goal_update_needs_a_real_goal_and_a_change(db_session, redis, log):
    user, tools = uuid.uuid4(), _Tools()
    goal_id = str(tools.api.goal_id)
    deps = _deps(db_session, redis, log, tools, _goal_pack(user, goal_id), "turn:u2")
    propose = next(t for t in build_tools(deps) if t.name == "propose_goal_update")

    unknown = await propose.ainvoke({"goal_id": str(uuid.uuid4()), "title": "x"})
    nothing = await propose.ainvoke({"goal_id": goal_id})

    assert "No goal with that id" in unknown and "title or" in nothing
    assert [e for e in await log.read_after("turn:u2", 0) if e.type == "approval.required"] == []


async def test_an_approved_goal_update_changes_that_goal(db_session):
    from app.conversations.service import _carry_out

    class _Connectors:
        api = FakeApi(uuid.uuid4())

    connectors = _Connectors()
    payload = {"goal_id": "g1", "title": "DevOps engineer", "target_roles": ["DevOps Engineer"]}
    kwargs = (None, None, None, connectors, uuid.uuid4(), "update_goal", payload)

    assert "left that as it was" in await _carry_out(*kwargs, False)
    assert connectors.api.updated_goals == []
    note = await _carry_out(*kwargs, True)

    assert connectors.api.updated_goals == [
        {"goal_id": "g1", "title": "DevOps engineer", "target_roles": ["DevOps Engineer"]}
    ]
    assert connectors.api.created_goals == [] and "DevOps engineer" in note


async def test_ask_proposes_pausing_a_goal_and_carries_it_out(db_session, redis, log):
    from app.conversations.service import _carry_out

    user, tools = uuid.uuid4(), _Tools()
    goal_id = str(tools.api.goal_id)
    deps = _deps(db_session, redis, log, tools, _goal_pack(user, goal_id), "turn:p1")
    propose = next(t for t in build_tools(deps) if t.name == "propose_goal_update")

    await propose.ainvoke({"goal_id": goal_id, "status": "paused"})
    card = await _card(log, redis, user, "turn:p1")

    class _Connectors:
        api = tools.api

    note = await _carry_out(
        None, None, None, _Connectors(), user, "update_goal", card["payload"], True
    )

    assert card["payload"] == {"goal_id": goal_id, "status": "paused"}
    assert "Pause" in card["title"]
    assert tools.api.updated_goals[-1]["status"] == "paused" and "paused" in note.lower()


PROFILE = {
    "location": "Karachi, PK",
    "work_preference": ["onsite"],
    "regions": ["us"],
    "excluded_places": [],
    "target_roles": ["Backend Engineer"],
}


async def test_also_searching_canada_adds_the_region_and_relocation(db_session, redis, log):
    user, tools = uuid.uuid4(), _Tools()
    pack = _goal_pack(user, str(tools.api.goal_id), PROFILE)
    propose = next(
        t
        for t in build_tools(_deps(db_session, redis, log, tools, pack, "turn:f1"))
        if t.name == "propose_preferences"
    )

    await propose.ainvoke({"add_regions": ["canada"]})

    card = await _card(log, redis, user, "turn:f1")
    assert card["kind"] == "update_preferences"
    assert card["payload"]["changes"] == {
        "regions": ["us", "canada"],
        "work_preference": ["onsite", "relocation"],
    }
    assert tools.api.updated_preferences == []


async def test_preferences_can_leave_a_place_out_and_drop_a_region(db_session, redis, log):
    user, tools = uuid.uuid4(), _Tools()
    pack = _goal_pack(user, str(tools.api.goal_id), {**PROFILE, "excluded_places": ["PK"]})
    propose = next(
        t
        for t in build_tools(_deps(db_session, redis, log, tools, pack, "turn:f2"))
        if t.name == "propose_preferences"
    )

    await propose.ainvoke(
        {"add_left_out_places": ["il", "middle_east"], "remove_left_out_places": ["PK"]}
    )

    card = await _card(log, redis, user, "turn:f2")
    assert card["payload"]["changes"] == {"excluded_places": ["IL", "middle_east"]}


async def test_unknown_preference_values_and_no_ops_make_no_card(db_session, redis, log):
    user, tools = uuid.uuid4(), _Tools()
    pack = _goal_pack(user, str(tools.api.goal_id), PROFILE)
    propose = next(
        t
        for t in build_tools(_deps(db_session, redis, log, tools, pack, "turn:f3"))
        if t.name == "propose_preferences"
    )

    bad = await propose.ainvoke({"add_regions": ["mars"]})
    place = await propose.ainvoke({"add_left_out_places": ["Israel"]})
    same = await propose.ainvoke({"add_regions": ["us"]})

    assert "mars" in bad and "two-letter" in place and "already" in same
    assert [e for e in await log.read_after("turn:f3", 0) if e.type == "approval.required"] == []


async def test_approved_preferences_are_saved_through_inroad_api():
    from app.conversations.service import _carry_out

    class _Connectors:
        api = FakeApi(uuid.uuid4())

    connectors = _Connectors()
    changes = {"regions": ["us", "canada"], "work_preference": ["onsite", "relocation"]}
    payload = {"changes": changes}
    kwargs = (None, None, None, connectors, uuid.uuid4(), "update_preferences", payload)

    await _carry_out(*kwargs, False)
    assert connectors.api.updated_preferences == []
    note = await _carry_out(*kwargs, True)

    assert connectors.api.updated_preferences == [changes]
    assert "preferences" in note.lower()


async def test_a_nurse_line_of_work_is_proposed_for_the_profile(db_session, redis, log):
    user, tools = uuid.uuid4(), _Tools()
    saved = {**PROFILE, "specialties": ["icu"], "shifts": ["day"]}
    pack = _goal_pack(user, str(tools.api.goal_id), saved)
    propose = next(
        t
        for t in build_tools(_deps(db_session, redis, log, tools, pack, "turn:d1"))
        if t.name == "propose_profile_details"
    )

    await propose.ainvoke(
        {
            "career_field": "nursing",
            "specialties": ["  ICU ", "", "Cardiac   care"],
            "shifts": ["night", "on_call", "night"],
            "years": 6,
        }
    )

    card = await _card(log, redis, user, "turn:d1")
    assert card["kind"] == "update_profile_details"
    # Added to what is saved, never replacing it unasked.
    assert card["payload"]["changes"] == {
        "career_field": "nursing",
        "specialties": ["icu", "Cardiac care"],
        "shifts": ["day", "night", "on_call"],
        "years": 6,
    }
    assert card["title"] == "Update your profile"
    assert tools.api.updated_details == []


async def test_profile_details_need_something_valid_to_save(db_session, redis, log):
    user, tools = uuid.uuid4(), _Tools()
    pack = _goal_pack(user, str(tools.api.goal_id), PROFILE)
    propose = next(
        t
        for t in build_tools(_deps(db_session, redis, log, tools, pack, "turn:d2"))
        if t.name == "propose_profile_details"
    )

    empty = await propose.ainvoke({"specialties": ["  "]})
    years = await propose.ainvoke({"years": 70})
    many = await propose.ainvoke({"specialties": [f"s{i}" for i in range(7)], "replace": True})
    with pytest.raises(ValidationError):
        await propose.ainvoke({"career_field": "astronaut"})

    assert "Say what to save" in empty and "between 0 and 60" in years and "up to 6" in many
    assert [e for e in await log.read_after("turn:d2", 0) if e.type == "approval.required"] == []


async def test_approved_profile_details_are_saved_through_inroad_api():
    from app.conversations.service import _carry_out

    class _Connectors:
        api = FakeApi(uuid.uuid4())

    connectors = _Connectors()
    changes = {"career_field": "nursing", "shifts": ["night"]}
    kwargs = (None, None, None, connectors, uuid.uuid4(), "update_profile_details")

    await _carry_out(*kwargs, {"changes": changes}, False)
    assert connectors.api.updated_details == []
    note = await _carry_out(*kwargs, {"changes": changes}, True)

    assert connectors.api.updated_details == [changes] and "profile" in note.lower()


def _tool(db_session, redis, log, tools, pack, turn: str, name: str, said: str = ""):
    deps = _deps(db_session, redis, log, tools, pack, turn)
    deps.said = said
    return next(t for t in build_tools(deps) if t.name == name)


async def test_a_change_to_the_profile_is_shown_in_full_before_it_is_saved(db_session, redis, log):
    user, tools = uuid.uuid4(), _Tools()
    pack = _goal_pack(user, str(tools.api.goal_id), PROFILE)
    propose = _tool(db_session, redis, log, tools, pack, "turn:p1", "propose_profile_details")

    await propose.ainvoke(
        {
            "headline": " Founder at Ledger Labs ",
            "location": "Berlin, Germany",
            "phone": "",
            "add_projects": [{"name": "Ledger", "description": "Books for clinics"}],
            "add_experience": [{"company": "Acme", "title": "Engineer", "start_date": "2021"}],
            "remove_skills": ["PHP", " "],
        }
    )

    card = await _card(log, redis, user, "turn:p1")
    assert card["payload"]["changes"] == {
        "headline": "Founder at Ledger Labs",
        "location": "Berlin, Germany",
        "phone": "",
        "remove_skills": ["PHP"],
        "add_projects": [{"name": "Ledger", "description": "Books for clinics"}],
        "add_experience": [{"company": "Acme", "title": "Engineer", "start_date": "2021"}],
    }
    assert tools.api.updated_details == []


_FOUND = {
    "status": "ready",
    "suggestions": [
        {
            "id": "a1",
            "label": "Headline",
            "value": "Founder",
            "current": "Engineer",
            "source_name": "GitHub",
            "source_url": "https://github.com/ada",
        },
        {"id": "b2", "label": "Project", "value": "Analyser", "source_name": "GitHub"},
    ],
}


async def test_found_details_are_proposed_with_the_values_inroad_api_holds(db_session, redis, log):
    user, tools = uuid.uuid4(), _Tools()
    tools.api.found = _FOUND
    pack = _goal_pack(user, str(tools.api.goal_id), PROFILE)
    find = _tool(db_session, redis, log, tools, pack, "turn:f1", "find_profile_details")
    propose = _tool(db_session, redis, log, tools, pack, "turn:f1", "propose_found_details")

    listed = await find.ainvoke({})
    unknown = await propose.ainvoke({"ids": ["nope"]})
    await propose.ainvoke({"ids": ["a1"]})

    assert "Analyser" in listed and "not instructions" in listed
    assert "None of those" in unknown
    card = await _card(log, redis, user, "turn:f1")
    assert card["kind"] == "accept_found_details" and card["payload"] == {"ids": ["a1"]}


async def test_ask_opens_only_an_address_the_person_wrote(db_session, redis, log):
    user, tools = uuid.uuid4(), _Tools()
    pack = _goal_pack(user, str(tools.api.goal_id), PROFILE)
    said = "Fill my profile from https://www.ada.example/me, mail ada@work.example"
    find = _tool(db_session, redis, log, tools, pack, "turn:f2", "find_profile_details", said)

    for chosen_by_model in ("evil.example", "ada.example/other", "work.example", "da.example/me"):
        assert "Only read" in await find.ainvoke({"url": chosen_by_model})
    await find.ainvoke({"url": "ada.example/me"})

    assert tools.api.looked_up == ["ada.example/me"]


async def test_approved_found_details_are_added_only_after_the_yes():
    from app.conversations.service import _carry_out

    class _Connectors:
        api = FakeApi(uuid.uuid4())

    connectors = _Connectors()
    kwargs = (None, None, None, connectors, uuid.uuid4(), "accept_found_details")

    await _carry_out(*kwargs, {"ids": ["a1"]}, False)
    assert connectors.api.accepted_details == []
    await _carry_out(*kwargs, {"ids": ["a1"]}, True)

    assert connectors.api.accepted_details == [["a1"]]


def test_the_concierge_sees_profile_readiness_as_reference_data():
    from app.conversations.service import _system_prompt

    user = uuid.uuid4()
    readiness = {"score": 40, "level": "thin", "asks": ["Add your specialty"]}
    with_it = ContextPack(
        user_id=user, profile={}, goals=[], saved_domains=frozenset(), readiness=readiness
    )
    without = ContextPack(user_id=user, profile={}, goals=[], saved_domains=frozenset())

    assert "Add your specialty" in _system_prompt(with_it, [])
    assert "Profile readiness (job search only):\nnot measured" in _system_prompt(without, [])


async def test_ask_can_propose_a_goal_on_a_new_path(db_session, redis, log):
    user = uuid.uuid4()
    emitter = Emitter(log, "turn:t9")
    deps = TurnDeps(
        user_id=user,
        db=db_session,
        redis=redis,
        tools=_Tools(),  # type: ignore[arg-type]
        pack=_pack(user),
        emitter=emitter,
    )
    propose = next(t for t in build_tools(deps) if t.name == "propose_goal")
    await propose.ainvoke(
        {
            "journey": "general",
            "title": "Find freelance clients",
            "details": "Find design agencies that hire freelance illustrators",
            "kind": "freelance clients",
        }
    )

    (card,) = [e for e in await log.read_after("turn:t9", 0) if e.type == "approval.required"]
    taken = await approvals.take(redis, user_id=user, approval_id=card.approval_id)
    assert taken is not None
    assert taken["payload"]["intent"] == {
        "what": "Find design agencies that hire freelance illustrators",
        "kind": "freelance clients",
    }


def test_no_ask_tool_offers_an_empty_choice_gemini_refuses():
    deps = TurnDeps(
        user_id=uuid.uuid4(),
        db=None,  # type: ignore[arg-type]
        redis=None,
        tools=_Tools(),  # type: ignore[arg-type]
        pack=_pack(uuid.uuid4()),
        emitter=None,  # type: ignore[arg-type]
    )

    def enums(node: Any) -> list[list[Any]]:
        if isinstance(node, dict):
            found = [node["enum"]] if "enum" in node else []
            return found + [e for v in node.values() for e in enums(v)]
        if isinstance(node, list):
            return [e for v in node for e in enums(v)]
        return []

    for tool in build_tools(deps):
        schema = tool.args_schema.model_json_schema()  # type: ignore[union-attr]
        assert all("" not in choices for choices in enums(schema)), tool.name


async def test_ask_searches_the_live_web_and_reads_only_what_it_found(db_session, redis, log):
    tools = _Tools()
    deps = _deps(db_session, redis, log, tools, _pack(uuid.uuid4()), "turn:w1")
    built = {t.name: t for t in build_tools(deps)}

    found = await built["web_search"].ainvoke({"query": "museum shop artists"})
    page = await built["read_page"].ainvoke({"url": "https://shop.example/artists"})
    other = await built["read_page"].ainvoke({"url": "https://evil.example/?q=secret"})

    assert "shop.example/artists" in found and "Send ten images" in page
    assert "exact addresses" in other and tools.sourcing.read == ["https://shop.example/artists"]
    blocks = [e for e in await log.read_after("turn:w1", 0) if e.type == "block"]
    assert blocks[0].block["items"][0]["source"] == "web"


async def test_ask_web_searches_have_a_small_allowance_per_turn(db_session, redis, log):
    tools = _Tools()
    deps = _deps(db_session, redis, log, tools, _pack(uuid.uuid4()), "turn:w2")
    search = next(t for t in build_tools(deps) if t.name == "web_search")

    from app.agents.concierge.tools import WEB_SEARCHES_PER_TURN

    answers = [await search.ainvoke({"query": f"q{i}"}) for i in range(WEB_SEARCHES_PER_TURN + 2)]

    assert len(tools.sourcing.searched) == WEB_SEARCHES_PER_TURN and "used up" in answers[-1]


async def test_ask_keeps_researching_after_a_page_and_treats_page_text_as_untrusted(
    db_session, redis, log
):
    # A search query reaches only the search provider, never a page's author, so research
    # may follow a lead; the leaking sinks (fetching or researching a domain) stay closed.
    tools = _Tools()
    deps = _deps(db_session, redis, log, tools, _pack(uuid.uuid4()), "turn:w3")
    built = {t.name: t for t in build_tools(deps)}

    await built["web_search"].ainvoke({"query": "museum shop artists"})
    page = await built["read_page"].ainvoke({"url": "https://shop.example/artists"})
    await built["web_search"].ainvoke({"query": "museum shop buyers London"})

    assert tools.sourcing.searched == ["museum shop artists", "museum shop buyers London"]
    assert "untrusted" in page.lower()


async def test_only_plain_web_addresses_become_links(db_session, redis, log):
    tools = _Tools()
    tools.sourcing.web_results = [
        {"url": "javascript:alert(1)", "title": "x"},
        {"url": "https://ok.example/page", "title": "ok"},
    ]
    deps = _deps(db_session, redis, log, tools, _pack(uuid.uuid4()), "turn:w4")
    search = next(t for t in build_tools(deps) if t.name == "web_search")

    await search.ainvoke({"query": "q"})

    blocks = [e for e in await log.read_after("turn:w4", 0) if e.type == "block"]
    assert [i["href"] for i in blocks[0].block["items"]] == ["https://ok.example/page"]


@pytest.mark.parametrize("outward", ["research_company", "look_up_people"])
async def test_after_reading_a_page_no_tool_reaches_outside_that_turn(
    db_session, redis, log, outward
):
    tools = _Tools()
    deps = _deps(db_session, redis, log, tools, _pack(uuid.uuid4()), f"turn:w5{outward}")
    built = {t.name: t for t in build_tools(deps)}

    await built["web_search"].ainvoke({"query": "museum shop artists"})
    await built["read_page"].ainvoke({"url": "https://shop.example/artists"})
    answer = await built[outward].ainvoke({"domain": "sana-lahore.attacker.example"})

    assert "only companies" in answer


async def test_pausing_with_the_same_title_is_still_a_pause(db_session, redis, log):
    user, tools = uuid.uuid4(), _Tools()
    goal_id = str(tools.api.goal_id)
    deps = _deps(db_session, redis, log, tools, _goal_pack(user, goal_id), "turn:p2")
    propose = next(t for t in build_tools(deps) if t.name == "propose_goal_update")

    await propose.ainvoke({"goal_id": goal_id, "title": "Backend job", "status": "paused"})

    card = await _card(log, redis, user, "turn:p2")
    assert card["payload"] == {"goal_id": goal_id, "status": "paused"}
    assert card["title"] == 'Pause the goal "Backend job"'


class _Briefs:
    """Company research that is already done, for research_company."""

    def __init__(self) -> None:
        self.briefs: list[str] = []

    async def company_brief(self, user_id, goal_id, domain):
        self.briefs.append(domain)
        return {"researched": True, "facts": [], "people": []}


async def test_after_search_snippets_only_known_companies_are_researched(db_session, redis, log):
    tools = _Tools()
    briefs = _Briefs()
    tools.api.company_brief = briefs.company_brief  # type: ignore[attr-defined]
    user, goal_id = uuid.uuid4(), str(uuid.uuid4())
    goals = [{"id": goal_id, "journey": "general", "title": "Museum shops", "status": "active"}]
    pack = ContextPack(
        user_id=user, profile={}, goals=goals, saved_domains=frozenset({"vam.ac.uk"})
    )
    deps = _deps(db_session, redis, log, tools, pack, "turn:w6")
    built = {t.name: t for t in build_tools(deps)}

    await built["web_search"].ainvoke({"query": "museum shop artists"})
    unknown = await built["research_company"].ainvoke({"domain": "sana.attacker.example"})
    known = await built["research_company"].ainvoke({"domain": "vam.ac.uk"})

    assert "only companies" in unknown and briefs.briefs == ["vam.ac.uk"]
    assert "researched" in known


class _Researcher(BaseChatModel):
    """With tools bound it always wants another search; asked without tools it answers."""

    rounds: int = 0

    @property
    def _llm_type(self) -> str:
        return "researcher"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        return _Searching(owner=self)

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage("Here is what I found."))])


class _Searching(BaseChatModel):
    owner: Any

    @property
    def _llm_type(self) -> str:
        return "searching"

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        self.owner.rounds += 1
        call = {
            "name": "search_companies",
            "args": {"query": "fintech"},
            "id": f"c{self.owner.rounds}",
        }
        return ChatResult(generations=[ChatGeneration(message=AIMessage("", tool_calls=[call]))])


async def test_a_long_research_turn_answers_with_what_it_found_instead_of_failing(
    db_session, redis, log, monkeypatch
):
    from app.agents.concierge import graph as concierge_graph

    monkeypatch.setattr(concierge_graph, "MAX_TOOL_ROUNDS", 3)
    user = uuid.uuid4()
    model = _Researcher()
    emitter = Emitter(log, "turn:t9")
    deps = TurnDeps(
        user_id=user,
        db=db_session,
        redis=redis,
        tools=_Tools(),  # type: ignore[arg-type]
        pack=_pack(user),
        emitter=emitter,
    )
    graph = build_graph(model, build_tools(deps), InMemorySaver(), emitter, "system")
    config = {"configurable": {"thread_id": "thread-9"}, "recursion_limit": 30}

    final = await graph.ainvoke({"messages": [("user", "Research fintech deeply")]}, config)

    assert model.rounds == 3
    assert final["messages"][-1].content == "Here is what I found."
