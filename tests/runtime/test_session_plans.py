"""The super agent's research sessions: the model proposes objectives, code adds them
beside the journey's own required missions, a review round runs when little came back,
and what was tried is kept so the next run does not repeat it."""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from sqlalchemy import select

from app.agents.session import agent as session_agent
from app.catalog.plan import InvalidPlan, MissionSpec, PlanSpec, validate_plan
from app.journeys.playbooks import default_plan
from app.llm.registry import NoUserKeys
from app.memory.models import Episode
from app.planner import sessions
from app.runs import service as runs_service
from app.runs.models import Mission
from tests.runtime.test_concierge import ScriptedModel
from tests.runtime.test_journey_runs import _Api, _execute, _goal, _tools

GOAL = {"id": "g", "journey": "meet_people", "title": "Meet climate founders", "intent": {}}


def _ids(plan: PlanSpec) -> list[str]:
    return [m.id for m in plan.missions]


def test_sessions_run_beside_the_required_missions_and_before_the_writers():
    base = default_plan(GOAL, {}, handed_off=True)

    plan = sessions.with_sessions(base, ["Find climate founders in Berlin", "Find climate events"])

    assert [m.agent for m in plan.missions] == [
        "people_search",
        "research_session",
        "research_session",
        "outreach_handoff",
    ]
    assert len(set(_ids(plan))) == 4
    handoff = plan.missions[-1]
    # People the sessions save are written to too, once they are done.
    assert {m.id for m in plan.missions if m.agent == "research_session"} <= set(handoff.after)
    validate_plan(plan, allow_handoff_only=True)


def test_the_required_missions_are_never_dropped_or_changed():
    base = default_plan(GOAL, {}, handed_off=True)
    plan = sessions.with_sessions(base, ["Find climate founders in Berlin"])
    required = [m for m in plan.missions if m.agent != "research_session"]
    assert [(m.id, m.agent) for m in required] == [(m.id, m.agent) for m in base.missions]


def test_no_more_than_six_sessions_in_a_plan():
    base = default_plan(GOAL, {}, handed_off=True)
    objectives = [f"Look into climate topic number {i}" for i in range(9)]

    plan = sessions.with_sessions(base, objectives)

    assert sum(m.agent == "research_session" for m in plan.missions) == 6
    too_many = PlanSpec(
        missions=[
            MissionSpec(id=f"m{i}", agent="research_session", brief={"objective": objectives[i]})
            for i in range(7)
        ]
    )
    with pytest.raises(InvalidPlan):
        validate_plan(too_many)


def test_a_round_adds_only_new_sessions_with_fresh_ids():
    base = sessions.with_sessions(default_plan(GOAL, {}, handed_off=True), ["Find founders first"])

    more = sessions.round_plan(base, ["Find founders second"])

    assert [m.agent for m in more.missions] == ["research_session"]
    assert more.missions[0].id not in _ids(base)


def test_a_later_round_has_room_of_its_own_after_earlier_rounds_filled_the_plan():
    base = sessions.with_sessions(
        default_plan(GOAL, {}, handed_off=True), [f"Look {i} " * 3 for i in range(6)]
    )

    more = sessions.round_plan(base, ["Find founders at events"])
    none = sessions.round_plan(base, [])

    assert more is not None and [m.agent for m in more.missions] == ["research_session"]
    assert none is None


class _Model:
    def __init__(self, answer: Any) -> None:
        self.answer = answer

    async def ainvoke(self, prompt: str) -> Any:
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


async def _propose(monkeypatch, answer, tried=()):
    async def choose(*a: Any, **k: Any) -> Any:
        return object()

    monkeypatch.setattr(sessions, "resolve", choose)
    monkeypatch.setattr(sessions, "structured", lambda choice, schema: _Model(answer))
    return await sessions.propose(uuid.uuid4(), GOAL, {}, NoUserKeys(), tried=list(tried), past="")


async def test_objectives_are_cleaned_and_repeats_dropped(monkeypatch):
    answer = sessions.ObjectiveList(
        objectives=[
            "  Find climate founders in Berlin ",
            "find climate founders in berlin",
            "Already tried this exact search",
            "short",
        ]
    )

    got = await _propose(monkeypatch, answer, tried=["Already tried this exact search"])

    assert got == ["Find climate founders in Berlin"]


async def test_a_model_failure_means_no_sessions_not_a_failed_run(monkeypatch):
    assert await _propose(monkeypatch, RuntimeError("boom")) == []


async def test_a_rate_limited_proposal_is_logged_as_rate_limited(monkeypatch, caplog):
    from langchain_core.exceptions import ModelRateLimitError

    with caplog.at_level("WARNING"):
        assert await _propose(monkeypatch, ModelRateLimitError("quota")) == []

    record = next(r for r in caplog.records if r.message == "sessions.propose_failed")
    assert record.extra_fields["rate_limited"] is True  # type: ignore[attr-defined]
    assert record.extra_fields["error_class"] == "ModelRateLimitError"  # type: ignore[attr-defined]
    assert "quota" not in str(record.extra_fields)  # type: ignore[attr-defined]


# --- a whole run -----------------------------------------------------------------


async def test_a_run_reviews_and_tries_again_when_little_came_back(db_session, log, monkeypatch):
    goal_id = uuid.uuid4()
    api = _Api(_goal("freelance", goal_id))
    _tools(monkeypatch, api)
    asked: list[list[str]] = []
    rounds = [["First look at climate firms"], ["Second look at battery firms"], ["Third look"]]

    async def propose(user_id, goal, profile, resolver, *, tried, past, request=None):
        asked.append(list(tried))
        return rounds.pop(0) if rounds else []

    async def suggest(user_id, goal, resolver, *, found, tried):
        return [sessions.Suggestion(label="Look at funding", reason="r" * 5, objective="x" * 12)]

    async def model(ctx):
        return ScriptedModel(script=[AIMessage("", tool_calls=[_report_call()])])

    monkeypatch.setattr(sessions, "propose", propose)
    monkeypatch.setattr(sessions, "suggest", suggest)
    monkeypatch.setattr(session_agent, "_model", model)

    status, finished, plan = await _execute(db_session, log, uuid.uuid4(), goal_id)

    assert status == "completed", finished.summary
    # Nothing grounded came back, so each review round asked again, knowing what was tried.
    assert asked[0] == [] and asked[1] == ["First look at climate firms"]
    agents = (
        await db_session.scalars(
            select(Mission.agent).where(Mission.plan_id == uuid.UUID(finished.plan_id))
        )
    ).all()
    assert agents.count("research_session") == 3
    episode = await db_session.scalar(
        select(Episode).where(Episode.plan_id == uuid.UUID(finished.plan_id))
    )
    assert episode.outcome["suggestions"][0]["label"] == "Look at funding"


def _report_call() -> dict[str, Any]:
    return {"name": "report", "args": {"findings": []}, "id": "r1"}


async def test_a_run_without_sessions_is_the_playbook_as_before(db_session, log, monkeypatch):
    goal_id = uuid.uuid4()
    api = _Api(_goal("freelance", goal_id))
    _tools(monkeypatch, api)

    async def none(*args, **kwargs):
        return []

    monkeypatch.setattr(sessions, "propose", none)
    monkeypatch.setattr(sessions, "suggest", none)

    status, finished, plan = await _execute(db_session, log, uuid.uuid4(), goal_id)

    agents = (
        await db_session.scalars(
            select(Mission.agent).where(Mission.plan_id == uuid.UUID(finished.plan_id))
        )
    ).all()
    assert status == "completed" and "research_session" not in agents


class _Arq:
    def __init__(self) -> None:
        self.jobs: list[tuple[Any, ...]] = []

    async def enqueue_job(self, *args: Any, **kwargs: Any) -> None:
        self.jobs.append(args)


async def test_a_pressed_suggestion_starts_a_run_on_that_angle(db_session):
    arq, user, goal = _Arq(), uuid.uuid4(), uuid.uuid4()

    await runs_service.start(
        db_session,
        arq,  # type: ignore[arg-type]
        user_id=user,
        goal_id=goal,
        run_id=None,
        trigger="suggestion",
        capability=None,
        request="Find battery founders who spoke at events this year",
    )

    assert arq.jobs[0][-1] == "Find battery founders who spoke at events this year"


async def test_the_latest_suggestions_of_a_goal_are_listed_for_its_owner_only(
    api_client, db_session
):
    from app.memory import repository as memory

    user, goal = uuid.uuid4(), uuid.uuid4()
    suggestion = {
        "label": "Look at funding",
        "reason": "Two firms just raised",
        "objective": "x" * 12,
    }
    await memory.add_episode(
        db_session,
        user_id=user,
        goal_id=goal,
        plan_id=None,
        summary="s",
        outcome={"suggestions": [suggestion]},
    )
    await db_session.commit()

    mine = await api_client.get(f"/v1/goals/{goal}/suggestions", params={"user_id": str(user)})
    other = await api_client.get(
        f"/v1/goals/{goal}/suggestions", params={"user_id": str(uuid.uuid4())}
    )

    assert mine.json() == {"suggestions": [suggestion]}
    assert other.json() == {"suggestions": []}


async def test_a_later_run_does_not_repeat_what_earlier_runs_tried(db_session, log, monkeypatch):
    from app.memory import repository as memory

    goal_id, user = uuid.uuid4(), uuid.uuid4()
    api = _Api(_goal("freelance", goal_id))
    _tools(monkeypatch, api)
    await memory.add_episode(
        db_session,
        user_id=user,
        goal_id=goal_id,
        plan_id=None,
        summary="earlier run",
        outcome={"tried": ["Find climate founders in Berlin"]},
    )
    await db_session.commit()
    asked: list[list[str]] = []

    async def propose(user_id, goal, profile, resolver, *, tried, past, request=None):
        asked.append(list(tried))
        return []

    async def none(*args, **kwargs):
        return []

    monkeypatch.setattr(sessions, "propose", propose)
    monkeypatch.setattr(sessions, "suggest", none)

    await _execute(db_session, log, user, goal_id, trigger="daily_review")

    assert asked[0] == ["Find climate founders in Berlin"]


async def test_a_goal_change_cancels_the_goals_earlier_plans(db_session):
    from app.runs import repository

    arq, user, goal = _Arq(), uuid.uuid4(), uuid.uuid4()
    other_goal = uuid.uuid4()
    old = await repository.create_plan(
        db_session,
        user_id=user,
        goal_id=goal,
        api_run_id=None,
        trigger="goal_created",
        goal_intent_version=None,
    )
    other = await repository.create_plan(
        db_session,
        user_id=user,
        goal_id=other_goal,
        api_run_id=None,
        trigger="goal_created",
        goal_intent_version=None,
    )
    await db_session.commit()

    new = await runs_service.start(
        db_session,
        arq,  # type: ignore[arg-type]
        user_id=user,
        goal_id=goal,
        run_id=None,
        trigger="goal_changed",
        capability=None,
    )
    await repository.end_plan(
        db_session, user_id=user, plan_id=old.id, status="completed", error_code=None
    )

    assert (
        await repository.get_plan(db_session, user_id=user, plan_id=old.id)
    ).status == "cancelled"
    assert (
        await repository.get_plan(db_session, user_id=user, plan_id=other.id)
    ).status == "pending"
    assert (await repository.get_plan(db_session, user_id=user, plan_id=new)).status == "pending"


async def test_a_plan_cancelled_while_it_was_planning_is_not_started(db_session):
    from app.runs import repository

    user, goal = uuid.uuid4(), uuid.uuid4()
    plan = await repository.create_plan(
        db_session,
        user_id=user,
        goal_id=goal,
        api_run_id=None,
        trigger="suggestion",
        goal_intent_version=None,
    )
    await repository.cancel_goal_plans(db_session, user_id=user, goal_id=goal)

    started = await repository.start_plan(
        db_session,
        user_id=user,
        plan_id=plan.id,
        plan=default_plan(GOAL, {}),
        planner="playbook",
    )

    assert started is False
    row = await repository.get_plan(db_session, user_id=user, plan_id=plan.id)
    assert row is not None and row.status == "cancelled"


async def test_a_run_cancelled_by_a_goal_change_leaves_no_old_suggestions(
    db_session, log, monkeypatch
):
    from app.runs import repository

    goal_id, user = uuid.uuid4(), uuid.uuid4()
    api = _Api(_goal("freelance", goal_id))
    _tools(monkeypatch, api)

    async def none(*args, **kwargs):
        return []

    async def suggest_after_the_goal_changed(user_id, goal, resolver, *, found, tried):
        await repository.cancel_goal_plans(db_session, user_id=user_id, goal_id=goal_id)
        return [sessions.Suggestion(label="Old angle", reason="r" * 5, objective="x" * 12)]

    monkeypatch.setattr(sessions, "propose", none)
    monkeypatch.setattr(sessions, "suggest", suggest_after_the_goal_changed)
    monkeypatch.setattr(runs_service.settings, "research_sessions_enabled", True)

    status, finished, plan = await _execute(db_session, log, user, goal_id)

    assert status == "cancelled"
    episode = await db_session.scalar(select(Episode).where(Episode.plan_id == plan.id))
    assert episode is None


async def test_with_live_search_down_no_review_round_runs_and_the_outcome_says_so(
    db_session, log, monkeypatch
):
    goal_id = uuid.uuid4()
    api = _Api(_goal("freelance", goal_id))
    _tools(monkeypatch, api)
    asked: list[int] = []

    async def propose(user_id, goal, profile, resolver, *, tried, past, request=None):
        asked.append(1)
        return ["Look at climate firms on the web"]

    async def suggest(*args, **kwargs):
        return []

    async def search_down(self, query):
        self.budget.web_failed += 1
        return "Live web search is not available right now. Use our own data."

    script = [
        AIMessage("", tool_calls=[{"name": "web_search", "args": {"query": "x"}, "id": "w"}]),
        AIMessage("", tool_calls=[_report_call()]),
    ]

    async def model(ctx):
        return ScriptedModel(script=list(script))

    monkeypatch.setattr(sessions, "propose", propose)
    monkeypatch.setattr(sessions, "suggest", suggest)
    monkeypatch.setattr(session_agent._Session, "web_search", search_down)
    monkeypatch.setattr(session_agent, "_model", model)

    status, finished, plan = await _execute(db_session, log, uuid.uuid4(), goal_id)

    assert asked == [1]  # the first plan only: no review round on a dead search
    assert "live web search was not available" in finished.summary.lower()


def test_live_search_is_down_only_when_no_search_worked():
    from app.executor.budget import RunBudget

    budget = RunBudget()
    budget.web_failed += 2
    assert budget.web_down
    budget.web_ok += 1
    assert not budget.web_down and budget.web_failed == 2
