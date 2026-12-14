"""The super agent's plans: only catalogue agents with valid briefs and
backward dependencies run; the default plan runs when the planner cannot;
a job-seeker plan finds, judges and saves through inroad-api."""

from __future__ import annotations

import uuid

import pytest

from app.catalog.base import MissionContext
from app.catalog.plan import InvalidPlan, MissionSpec, PlanSpec, validate_plan
from app.executor.runner import run_plan
from app.journeys.playbooks import default_plan
from app.llm.registry import NoUserKeys
from app.planner.planner import make_plan
from app.runs import repository
from app.runs.models import Mission
from app.streaming.emitter import Emitter
from tests.runtime.fakes import FakeApi, FakeSourcing


def _plan(*missions: MissionSpec) -> PlanSpec:
    return PlanSpec(missions=list(missions))


def test_validator_refuses_unknown_agent():
    with pytest.raises(InvalidPlan):
        validate_plan(_plan(MissionSpec(id="m1", agent="hack_the_planet")))


def test_validator_refuses_forward_or_missing_dependency():
    with pytest.raises(InvalidPlan):
        validate_plan(
            _plan(
                MissionSpec(id="m1", agent="fit_judge", after=["m2"]),
                MissionSpec(id="m2", agent="company_scout", brief={"query": "fintech"}),
            )
        )


def test_validator_refuses_limit_over_cap():
    with pytest.raises(InvalidPlan):
        validate_plan(
            _plan(MissionSpec(id="m1", agent="company_scout", brief={"query": "x y", "limit": 500}))
        )


@pytest.mark.parametrize("journey", ["job_seeker", "founder", "something_new"])
def test_every_journey_has_a_valid_default_plan(journey):
    goal = {
        "id": "g",
        "journey": journey,
        "title": "Find fintech customers",
        "intent": {"customer_types": ["fintech startups"]},
    }
    plan = validate_plan(default_plan(goal, {"target_roles": ["Backend Engineer"]}))
    assert plan.missions


async def test_planner_falls_back_to_the_playbook_without_a_model():
    goal = {"id": "g", "journey": "founder", "title": "Customers", "intent": {}}
    plan, planner = await make_plan(uuid.uuid4(), goal, {}, NoUserKeys())
    assert planner == "playbook"
    assert [m.agent for m in plan.missions] == ["customer_scout", "fit_judge"]


async def test_job_seeker_plan_finds_judges_and_saves(db_session, log):
    user, goal_id = uuid.uuid4(), uuid.uuid4()
    api = FakeApi(goal_id)
    context = await api.context(user)
    goal = context["goals"][0]
    plan = validate_plan(default_plan(goal, context["profile"]))
    row = await repository.create_plan(
        db_session,
        user_id=user,
        goal_id=goal_id,
        api_run_id=None,
        trigger="test",
        goal_intent_version=1,
    )
    ctx = MissionContext(
        user_id=user,
        goal=goal,
        profile=context["profile"],
        saved_domains=frozenset({"saved.example"}),
        sourcing=FakeSourcing(),
        api=api,
        plan_id=row.id,
    )  # type: ignore[arg-type]

    results = await run_plan(
        db_session, plan_id=row.id, plan=plan, ctx=ctx, emitter=Emitter(log, f"plan:{row.id}")
    )

    saved = {m["domain"] for m in api.saved}
    assert "acme.example" in saved
    assert "saved.example" not in saved  # already saved by the person
    assert all(m["fit_reasons"] for m in api.saved)
    assert results["m4"].summary.endswith("saved to your goal")
    events = [e.type for e in await log.read_after(f"plan:{row.id}", 0)]
    assert events.count("mission.started") == events.count("mission.completed") == 4
    missions = (
        await db_session.execute(Mission.__table__.select().where(Mission.plan_id == row.id))
    ).all()
    assert {m.status for m in missions} == {"completed"}


@pytest.mark.parametrize("agent", ["role_scout", "company_scout", "customer_scout"])
def test_an_empty_country_means_no_country(agent):
    from app.catalog.registry import CATALOG

    brief = {
        "role_scout": {"roles": ["x y"]},
        "company_scout": {"query": "x y"},
        "customer_scout": {"terms": ["x y"]},
    }[agent]
    parsed = CATALOG[agent].brief_model.model_validate({**brief, "country": ""})
    assert parsed.country is None  # type: ignore[attr-defined]
