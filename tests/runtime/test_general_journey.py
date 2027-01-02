"""A goal outside the four journeys gets a pipeline of its own: the model says what the
goal needs, code builds the plan from the catalogue. What Introlee does not do is decided by
a list in code and said plainly."""

from __future__ import annotations

import uuid
from typing import Any, get_args

import pytest

from app.agents.people_search import agent as people_search
from app.catalog.plan import validate_plan
from app.connectors.base import ConnectorUnavailable
from app.connectors.inroad_api.tools import InroadApi
from app.journeys.limits import LIMITS, Need
from app.journeys.playbooks import default_plan
from app.llm.registry import NoUserKeys
from app.planner import journey
from app.runs.general import general_line
from app.runs.service import steps_from
from app.streaming.events import PlanFinished
from tests.runtime.test_journey_runs import _Api, _ctx, _execute, _tools

WHAT = "I am a freelance illustrator and I want clients who need book covers"
PEOPLE = {"who": "art directors at book publishers", "why": "They commission covers", "where": []}
BRIEF = {
    "need": "find",
    "good_result": "publishers that commission freelance cover artists",
    "companies": ["book publishers"],
    "people": PEOPLE,
    "research": ["Find independent publishers that commission freelance illustrators"],
}


def _goal(goal_id: uuid.UUID | None = None, what: str = WHAT) -> dict[str, Any]:
    return {
        "id": str(goal_id or uuid.uuid4()),
        "journey": "general",
        "title": "Freelance clients",
        "intent": {"what": what, "kind": "Freelance clients"},
        "status": "active",
        "priority": 1,
    }


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.setattr(people_search, "POLL_SECONDS", 0)
    monkeypatch.setattr(people_search, "BUSY_RETRY_SECONDS", 0)


@pytest.fixture
def answers(monkeypatch):
    """What the model says the goal needs; an exception is the model being down."""
    prompts: list[str] = []

    def use(brief: Any) -> list[str]:
        class _Model:
            async def ainvoke(self, prompt: str) -> Any:
                prompts.append(prompt)
                if isinstance(brief, Exception):
                    raise brief
                return brief

        async def choose(*args: Any, **kwargs: Any) -> Any:
            return type("Choice", (), {"provider": "fake", "model": "m"})()

        monkeypatch.setattr(journey, "resolve", choose)
        monkeypatch.setattr(journey, "structured", lambda choice, schema: _Model())
        return prompts

    return use


async def _plan(goal: dict[str, Any] | None = None, **kwargs: Any) -> journey.JourneyPlan:
    options: dict[str, Any] = {"tried": [], "past": "", **kwargs}
    return await journey.plan_journey(uuid.uuid4(), goal or _goal(), {}, NoUserKeys(), **options)


def _agents(plan: Any) -> list[str]:
    return [m.agent for m in plan.missions]


async def test_the_goal_gets_companies_people_research_and_drafts(answers):
    answers(BRIEF)

    made = await _plan()

    assert made.plan is not None and made.limit is None
    assert _agents(made.plan) == [
        "company_scout",
        "fit_judge",
        "match_saver",
        "people_search",
        "research_session",
        "outreach_handoff",
    ]
    people = next(m for m in made.plan.missions if m.agent == "people_search")
    writer = made.plan.missions[-1]
    assert people.brief == PEOPLE and people.id in writer.after
    validate_plan(made.plan, allow_handoff_only=True)
    # Sessions judge what they find by what a good result is for this goal.
    assert made.goal["intent"]["good_result"] == BRIEF["good_result"]


async def test_nobody_is_written_to_when_the_goal_needs_no_people(answers):
    answers({**BRIEF, "people": None, "companies": []})

    made = await _plan()

    assert _agents(made.plan) == ["research_session"]


async def test_research_always_runs_even_when_the_model_proposes_none(answers):
    answers({**BRIEF, "research": [], "people": None, "companies": []})

    made = await _plan()

    [session] = made.plan.missions
    assert WHAT in session.brief["objective"]


async def test_a_model_that_is_down_still_gets_the_goal_researched(answers):
    answers(RuntimeError("down"))

    made = await _plan()

    assert made.planner == "playbook" and _agents(made.plan) == ["research_session"]
    assert made.plan == default_plan(_goal(), {})


async def test_what_was_tried_is_not_repeated_and_a_request_comes_first(answers):
    prompts = answers({**BRIEF, "research": [BRIEF["research"][0], "Find open calls for covers"]})

    made = await _plan(tried=[BRIEF["research"][0]], request="Look at magazine publishers in Leeds")

    assert made.objectives == ["Look at magazine publishers in Leeds", "Find open calls for covers"]
    assert "Look at magazine publishers in Leeds" in prompts[0]


async def test_company_kinds_searched_are_remembered_so_the_next_run_looks_elsewhere(answers):
    prompts = answers(BRIEF)

    first = await _plan()
    await _plan(tried=first.tried)

    assert first.tried == [*first.objectives, 'Company search: "book publishers"']
    assert '- Company search: "book publishers"' in prompts[1]


async def test_a_kind_already_searched_is_left_out_unless_the_person_asks_again(answers):
    answers({**BRIEF, "companies": ["Book Publishers", "literary magazines"]})
    tried = ['Company search: "book publishers"']

    made = await _plan(tried=tried)
    again = await _plan(tried=tried, request="Look for book publishers again")

    def searched(plan: Any) -> list[str]:
        return [m.brief["query"] for m in plan.missions if m.agent == "company_scout"]

    assert searched(made.plan) == ["literary magazines"]
    assert searched(again.plan) == ["Book Publishers", "literary magazines"]


async def test_wrong_shapes_from_the_model_are_cleaned_not_fatal(answers):
    answers(
        {
            **BRIEF,
            "companies": ["book publishers", "x", "p" * 300, "magazines", "zines"],
            "country": "United Kingdom",
            "people": {"who": "w" * 400, "why": "y" * 900, "where": ["Leeds"] * 9},
        }
    )

    made = await _plan()

    assert made.planner != "playbook"
    assert _agents(made.plan).count("company_scout") == 2
    validate_plan(made.plan, allow_handoff_only=True)


# --- what Introlee does not do ------------------------------------------------------


def test_every_need_but_finding_has_its_answer_in_code():
    assert set(get_args(Need)) - set(LIMITS) == {"find"}


async def test_a_goal_we_do_not_serve_is_only_researched_and_never_written_for(answers):
    answers({**BRIEF, "need": "visa_application"})

    made = await _plan()

    assert made.limit is LIMITS["visa_application"]
    assert _agents(made.plan) == ["research_session"]


async def test_a_goal_we_do_not_serve_never_becomes_a_search_when_research_is_off(
    answers, monkeypatch
):
    monkeypatch.setattr(journey.settings, "research_sessions_enabled", False)
    answers({**BRIEF, "need": "visa_application"})

    made = await _plan()

    assert made.plan is None and made.limit is LIMITS["visa_application"]


async def test_a_private_person_is_never_looked_up(answers):
    answers({**BRIEF, "need": "private_person"})

    made = await _plan(request="Find her new address")

    assert made.plan is None and made.limit is LIMITS["private_person"]


async def test_a_goal_that_is_refused_ends_with_the_reason_and_is_counted(
    db_session, log, monkeypatch, answers, caplog
):
    goal_id = uuid.uuid4()
    api = _Api(_goal(goal_id, "Find where my ex lives"))
    _tools(monkeypatch, api)
    answers({**BRIEF, "need": "private_person"})

    with caplog.at_level("INFO"):
        status, finished, _ = await _execute(db_session, log, uuid.uuid4(), goal_id)

    assert status == "completed" and finished.summary == LIMITS["private_person"].say
    assert api.calls == [] and api.saved == []
    record = next(r for r in caplog.records if r.message == "journey.unserved")
    assert record.extra_fields["need"] == "private_person"  # type: ignore[attr-defined]
    assert "ex lives" not in str(record.extra_fields)  # type: ignore[attr-defined]


def test_a_plan_that_ended_while_planning_is_not_still_planning():
    steps = steps_from([PlanFinished(plan_id="p", status="completed", summary="We can't")])

    assert steps[0]["state"] == "done"


# --- the people part --------------------------------------------------------------


async def test_the_people_search_opens_its_own_run_with_the_goals_words_and_ends_it():
    api = _Api(_goal())
    ctx = _ctx(api)
    ctx.run_id = None

    result = await people_search.AGENT.run(ctx, people_search.Brief(**PEOPLE), [])

    assert api.calls[0] == ("meet", PEOPLE)
    assert not result.failed and result.extra["people"] == 4
    assert api.finished == [(str(api.opens), "completed")]
    label = people_search.AGENT.step_label(people_search.Brief(**PEOPLE))
    assert "art directors at book publishers" in label


async def test_another_search_still_running_is_waited_for_then_left(monkeypatch):
    monkeypatch.setattr(people_search, "BUSY_TRIES", 3)
    api = _Api(_goal(), opens=ConnectorUnavailable("busy", status=409, code="runs_at_limit"))
    ctx = _ctx(api)
    ctx.run_id = None

    result = await people_search.AGENT.run(ctx, people_search.Brief(**PEOPLE), [])

    assert len(api.calls) == 3 and result.failed and api.finished == []


async def test_a_whole_run_finds_people_writes_to_them_and_says_so(
    db_session, log, monkeypatch, answers
):
    from langchain_core.messages import AIMessage

    from app.agents.outreach_handoff import agent as handoff
    from app.agents.outreach_writer.agent import Written
    from app.agents.session import agent as session_agent
    from app.planner import sessions
    from tests.runtime.test_concierge import ScriptedModel
    from tests.runtime.test_session_plans import _report_call

    async def write(*args: Any, **kwargs: Any) -> Written:
        return Written("s", "b", "held")

    async def none(*args: Any, **kwargs: Any) -> list[Any]:
        return []

    async def model(ctx: Any) -> Any:
        return ScriptedModel(script=[AIMessage("", tool_calls=[_report_call()])])

    monkeypatch.setattr(handoff.outreach_writer, "write", write)
    monkeypatch.setattr(session_agent, "_model", model)
    monkeypatch.setattr(sessions, "propose", none)
    monkeypatch.setattr(sessions, "suggest", none)
    goal_id = uuid.uuid4()
    api = _Api(_goal(goal_id))
    _tools(monkeypatch, api)
    answers(BRIEF)

    status, finished, _ = await _execute(db_session, log, uuid.uuid4(), goal_id)

    assert status == "completed", finished.summary
    assert api.calls[0] == ("meet", PEOPLE)
    assert "4 people" in finished.summary and "2 messages" in finished.summary


async def test_a_people_search_that_cannot_run_does_not_lose_the_rest(
    db_session, log, monkeypatch, answers
):
    from app.planner import sessions

    async def none(*args: Any, **kwargs: Any) -> list[Any]:
        return []

    monkeypatch.setattr(people_search, "BUSY_TRIES", 1)
    monkeypatch.setattr(sessions, "propose", none)
    monkeypatch.setattr(sessions, "suggest", none)
    goal_id = uuid.uuid4()
    api = _Api(_goal(goal_id), opens=ConnectorUnavailable("quota", status=429))
    _tools(monkeypatch, api)
    answers(BRIEF)

    status, finished, _ = await _execute(db_session, log, uuid.uuid4(), goal_id)

    assert status == "completed"
    assert "people search did not finish" in finished.summary


async def test_the_words_reach_inroad_api():
    sent: list[dict[str, Any]] = []

    class _Client:
        async def request(self, method: str, path: str, **kwargs: Any) -> Any:
            sent.append({"path": path, **kwargs})
            body = {"run_id": str(uuid.uuid4())}
            return type("R", (), {"status_code": 201, "content": b"x", "json": lambda s: body})()

    api = InroadApi(_Client())  # type: ignore[arg-type]
    await api.open_meet_people_run(uuid.uuid4(), "g", words=PEOPLE)
    await api.open_meet_people_run(uuid.uuid4(), "g", find_more=True)

    assert sent[0]["json"] == PEOPLE
    assert "json" not in sent[1] and sent[1]["params"] == {"find_more": "true"}


# --- what the person is told ------------------------------------------------------


def _line(
    people: dict[str, int] | None,
    drafts: dict[str, int] | None,
    limit: Any = None,
    failed: bool = False,
) -> str:
    from app.catalog.base import MissionResult
    from app.catalog.plan import MissionSpec, PlanSpec

    missions, results = [MissionSpec(id="m1", agent="match_saver", brief={})], {}
    results["m1"] = MissionResult(items=[{"domain": "a.example"}], summary="")
    if people is not None:
        missions.append(MissionSpec(id="m2", agent="people_search", brief=PEOPLE))
        results["m2"] = MissionResult(items=[], summary="", extra=people, failed=failed)
    if drafts is not None:
        missions.append(MissionSpec(id="m3", agent="outreach_handoff", brief={}, after=["m2"]))
        results["m3"] = MissionResult(items=[], summary="", extra=drafts)
    return general_line(PlanSpec(missions=missions), results, limit)


def test_the_summary_names_companies_people_and_drafts():
    line = _line({"people": 4, "new": 4, "with_email": 2}, {"written": 2, "refused": 0})

    assert "1 company" in line and "4 people" in line
    assert "2 messages" in line and "wait for you" in line


def test_a_message_written_is_told_even_when_the_people_search_failed():
    line = _line({}, {"written": 1, "refused": 0}, failed=True)

    assert "did not finish" in line and "1 message written. It waits for you." in line


def test_people_without_an_email_come_with_what_to_do_about_it():
    line = _line({"people": 4, "new": 4, "with_email": 0}, {"written": 0, "refused": 0})

    assert "Hunter or Apollo" in line and "message" in line


def test_a_limit_is_said_first():
    line = _line(None, None, LIMITS["visa_application"])

    assert line.startswith(LIMITS["visa_application"].say)
