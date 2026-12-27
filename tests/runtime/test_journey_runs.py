"""Every journey runs its own real search when agents starts it: a founder
goal's customer search, a meet goal's people search, an explore goal's
industry map. Results are read back from where the screens read them."""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from app.agents.industry_map import agent as industry_map
from app.agents.outreach_handoff import agent as outreach_handoff
from app.agents.outreach_writer.agent import Written
from app.agents.people_search import agent as people_search
from app.catalog.base import MissionContext
from app.catalog.plan import validate_plan
from app.connectors.base import ConnectorUnavailable
from app.connectors.inroad_api.tools import DraftRefused
from app.industry import service as industry_service
from app.journeys.playbooks import default_plan
from app.llm.registry import NoUserKeys
from app.planner import planner
from app.runs import repository
from app.runs import service as runs_service
from tests.runtime.fakes import FakeApi, FakeSourcing


def _goal(journey: str, goal_id: uuid.UUID | None = None, **intent: Any) -> dict[str, Any]:
    return {
        "id": str(goal_id or uuid.uuid4()),
        "journey": journey,
        "title": "My goal",
        "intent": intent,
        "status": "active",
        "priority": 1,
    }


class _Api(FakeApi):
    def __init__(self, goal: dict[str, Any], opens: uuid.UUID | Exception | None = None) -> None:
        super().__init__(uuid.UUID(goal["id"]))
        self.goal = goal
        self.opens = opens or uuid.uuid4()
        self.calls: list[tuple[str, Any]] = []

    async def context(self, user_id):
        return {"profile": {}, "goals": [self.goal], "saved_companies": []}

    async def _open(self, name: str, extra: Any = None):
        self.calls.append((name, extra))
        if isinstance(self.opens, Exception):
            raise self.opens
        return self.opens

    async def open_meet_people_run(self, user_id, goal_id, *, find_more=False, words=None):
        return await self._open("meet", words or find_more)

    async def open_founder_run(self, user_id, goal_id):
        return await self._open("founder")

    async def start_meet_people_stage(self, user_id, goal_id, run_id):
        self.calls.append(("meet_stage", run_id))

    async def meet_people_stage(self, user_id, goal_id, run_id):
        return {"status": "done", "counts": {"people": 4, "new": 3}}

    async def fresh_contacts(self, user_id, goal_id, limit):
        return [
            {"person_id": str(uuid.uuid4()), "person_name": n, "company_name": "Co", "domain": None}
            for n in ("Ana", "Ben")
        ]


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.setattr(people_search, "POLL_SECONDS", 0)


def _ctx(api: _Api, redis: Any = None, sourcing: Any = None) -> MissionContext:
    return MissionContext(
        user_id=uuid.uuid4(),
        goal=api.goal,
        profile={},
        saved_domains=frozenset(),
        sourcing=sourcing or FakeSourcing(),  # type: ignore[arg-type]
        api=api,  # type: ignore[arg-type]
        run_id=uuid.uuid4(),
        redis=redis,
        keys=NoUserKeys(),
    )


def _agents(plan) -> list[str]:
    return [m.agent for m in plan.missions]


def test_each_journey_has_its_own_plan():
    meet = _goal("meet_people", who="PMs")
    founder = _goal("founder")
    explore = _goal("explore", industry="Batteries")

    assert _agents(default_plan(meet, {}, handed_off=True)) == ["people_search", "outreach_handoff"]
    assert _agents(default_plan(founder, {}, handed_off=True))[-2:] == [
        "founder_saver",
        "outreach_handoff",
    ]
    plan = default_plan(explore, {})
    assert _agents(plan) == ["industry_map"]
    assert plan.missions[0].brief == {"industry": "Batteries"}
    validate_plan(plan, allow_handoff_only=True)


async def test_the_model_never_replans_an_industry_map(monkeypatch):
    async def no_model(*args, **kwargs):
        raise AssertionError("the model must not be asked")

    monkeypatch.setattr(planner, "resolve", no_model)
    plan, by = await planner.make_plan(uuid.uuid4(), _goal("explore"), {}, NoUserKeys())
    assert by == "playbook" and _agents(plan) == ["industry_map"]


async def test_the_people_search_follows_its_stage_and_says_what_it_found():
    api = _Api(_goal("meet_people"))

    result = await people_search.AGENT.run(_ctx(api), people_search.Brief(), [])

    assert not result.failed and result.extra == {"people": 4, "new": 3}
    assert "4 people" in result.summary


async def test_drafts_are_written_for_the_best_people_and_refusals_are_counted(monkeypatch):
    outcomes = [Written("s", "b", "scheduled"), DraftRefused("person_context_missing", "x")]

    async def write(*args, **kwargs):
        assert kwargs.get("hold", False) is False
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(outreach_handoff.outreach_writer, "write", write)
    api = _Api(_goal("meet_people"))

    result = await outreach_handoff.AGENT.run(_ctx(api), outreach_handoff.Brief(), [])

    assert result.extra == {"written": 1, "scheduled": 1, "refused": 1}
    assert "1 message" in result.summary and "1 without enough" in result.summary


async def test_an_industry_map_is_made_once_a_day(redis, monkeypatch):
    built: list[str] = []

    async def build(sourcing, write, *, industry):
        built.append(industry)
        return {"industry": industry, "companies": [{"name": "A"}], "roles": [], "primer": ""}

    monkeypatch.setattr(industry_service, "build", build)
    api = _Api(_goal("explore", industry="Batteries"))
    ctx = _ctx(api, redis=redis)

    first = await industry_map.AGENT.run(ctx, industry_map.Brief(industry="Batteries"), [])
    again = await industry_map.AGENT.run(ctx, industry_map.Brief(industry="batteries "), [])

    assert built == ["Batteries"] and not first.failed and first.summary == again.summary


def _tools(monkeypatch, api: _Api) -> None:
    async def aclose() -> None:
        return None

    tools = SimpleNamespace(api=api, sourcing=FakeSourcing(), keys=NoUserKeys(), aclose=aclose)
    monkeypatch.setattr(runs_service, "build_tools", lambda capability: tools)


async def _execute(db_session, log, user, goal_id, trigger="ask_inroad"):
    plan = await repository.create_plan(
        db_session,
        user_id=user,
        goal_id=goal_id,
        api_run_id=None,
        trigger=trigger,
        goal_intent_version=None,
    )
    await db_session.commit()
    status = await runs_service.execute(db_session, log, plan_id=plan.id, user_id=user)
    events = await log.read_after(runs_service.stream_key(plan.id), 0)
    return status, next(e for e in events if e.type == "plan.finished"), plan


async def test_a_meet_goal_searches_on_a_run_it_opens(db_session, log, monkeypatch):
    goal_id = uuid.uuid4()
    api = _Api(_goal("meet_people", goal_id, who="PMs"))
    _tools(monkeypatch, api)
    monkeypatch.setattr(outreach_handoff.outreach_writer, "write", _refuses)

    status, finished, plan = await _execute(
        db_session, log, uuid.uuid4(), goal_id, trigger="daily_review"
    )

    assert status == "completed", finished.summary
    assert api.calls[0] == ("meet", True)  # the daily review finds more, not the same again
    assert "4 people" in finished.summary


async def _refuses(*args, **kwargs):
    raise DraftRefused("person_context_missing", "x")


async def test_a_founder_product_not_filled_in_says_so(db_session, log, monkeypatch):
    goal_id = uuid.uuid4()
    api = _Api(
        _goal("founder", goal_id),
        opens=ConnectorUnavailable("422", status=422, code="founder_product_incomplete"),
    )
    _tools(monkeypatch, api)

    status, finished, _ = await _execute(db_session, log, uuid.uuid4(), goal_id)

    assert status == "failed" and "product" in finished.summary.lower()
