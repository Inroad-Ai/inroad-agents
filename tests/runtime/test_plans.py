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
    assert [m.agent for m in plan.missions] == ["customer_scout", "fit_judge", "match_saver"]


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
    streamed = await log.read_after(f"plan:{row.id}", 0)
    events = [e.type for e in streamed]
    assert events.count("mission.started") == events.count("mission.completed") == 4
    # The same ids as the plan shown up front, so the UI can match them.
    assert {e.mission_id for e in streamed if e.type == "mission.started"} == {
        "m1",
        "m2",
        "m3",
        "m4",
    }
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


def test_all_failed_or_failed_save_is_a_failed_plan():
    from app.catalog.base import MissionResult
    from app.runs.service import outcome_of

    ok, bad = MissionResult(items=[], summary="ok"), MissionResult([], "x", failed=True)
    assert outcome_of({"m1": bad, "m2": bad}, set()) == ("failed", "missions_failed")
    assert outcome_of({"m1": ok, "m4": bad}, {"m4"}) == ("failed", "save_failed")
    assert outcome_of({"m1": ok, "m2": bad}, set()) == ("completed", None)


def test_dead_sources_fail_the_plan_even_when_another_mission_worked():
    from app.catalog.base import MissionResult
    from app.runs.service import outcome_of

    ok, bad = MissionResult(items=[], summary="ok"), MissionResult([], "x", failed=True)
    results = {"m1": bad, "m2": bad, "m3": ok}

    assert outcome_of(results, set(), {"m1", "m2"}) == ("failed", "source_failed")
    assert outcome_of({**results, "m2": ok}, set(), {"m1", "m2"}) == ("completed", None)


def test_saver_must_come_after_a_fit_judge():
    with pytest.raises(InvalidPlan):
        validate_plan(
            _plan(
                MissionSpec(id="m1", agent="company_scout", brief={"query": "fintech"}),
                MissionSpec(id="m2", agent="match_saver", after=["m1"]),
            )
        )
    with pytest.raises(InvalidPlan):
        validate_plan(_plan(MissionSpec(id="m1", agent="match_saver")))


def test_brief_terms_are_bounded():
    with pytest.raises(InvalidPlan):
        validate_plan(_plan(MissionSpec(id="m1", agent="customer_scout", brief={"terms": ["x"]})))
    with pytest.raises(InvalidPlan):
        validate_plan(_plan(MissionSpec(id="m1", agent="role_scout", brief={"roles": ["r" * 200]})))


async def test_fit_judge_drops_an_irrelevant_hiring_company():
    from app.agents.fit_judge.agent import Brief, run
    from app.catalog.base import MissionContext

    ctx = MissionContext(
        user_id=uuid.uuid4(),
        goal={},
        profile={},
        saved_domains=frozenset(),
        sourcing=None,
        api=None,
    )  # type: ignore[arg-type]
    items = [
        {
            "domain": "bakery.example",
            "name": "Bakery",
            "industry": "Bread",
            "open_jobs": 3,
            "source": "s",
        },
        {
            "domain": "pay.example",
            "name": "Pay",
            "industry": "Payments software",
            "open_jobs": 1,
            "source": "s",
        },
        {
            "domain": "qa.example",
            "matched_role_title": "Sales Engineer",
            "open_jobs": 1,
            "source": "s",
        },
    ]
    brief = Brief(target_roles=["QA Engineer"], terms=["payments"])
    kept = {i["domain"] for i in (await run(ctx, brief, items)).items}
    assert kept == {"pay.example"}


async def test_customer_match_needs_more_than_the_search_term():
    from app.agents.fit_judge.agent import Brief, run
    from app.catalog.base import MissionContext

    ctx = MissionContext(
        user_id=uuid.uuid4(),
        goal={},
        profile={},
        saved_domains=frozenset(),
        sourcing=None,
        api=None,
    )  # type: ignore[arg-type]
    item = {
        "domain": "x.example",
        "name": "Xco",
        "industry": "Logistics",
        "matched_term": "dental clinics",
        "source": "s",
    }
    result = await run(ctx, Brief(terms=["dental clinics"], min_score=50), [item])
    assert result.items == []


async def test_saver_skips_items_the_api_would_refuse():
    from app.agents.match_saver.agent import Brief, run
    from app.catalog.base import MissionContext

    goal_id = uuid.uuid4()
    api = FakeApi(goal_id)
    ctx = MissionContext(
        user_id=uuid.uuid4(),
        goal={"id": str(goal_id)},
        profile={},
        saved_domains=frozenset(),
        sourcing=None,
        api=api,
    )  # type: ignore[arg-type]
    items = [
        {
            "domain": "ok.example",
            "matched_role_url": "https://jobs.example/1",
            "matched_role_title": "T" * 400,
            "fit_score": 70,
        },
        {"domain": "bad.example", "matched_role_url": "javascript:alert(1)", "fit_score": 70},
    ]
    await run(ctx, Brief(), items)
    assert [m["domain"] for m in api.saved] == ["ok.example", "bad.example"]
    assert len(api.saved[0]["matched_role_title"]) <= 300
    assert api.saved[1]["matched_role_url"] is None


def test_founder_terms_are_the_customer_type_names():
    goal = {
        "id": "g",
        "journey": "founder",
        "title": "Customers for Bookly",
        "intent": {
            "customer_types": [
                {
                    "id": "t1",
                    "kind": "company",
                    "name": "Dental clinics",
                    "description": "Private dental practices",
                    "signals": ["online booking"],
                },
                {
                    "id": "t2",
                    "kind": "company",
                    "name": "Physiotherapy clinics",
                    "description": "Physio practices",
                    "signals": ["appointments"],
                },
            ]
        },
    }
    plan = validate_plan(default_plan(goal, {}))
    assert plan.missions[0].brief["terms"] == ["Dental clinics", "Physiotherapy clinics"]


def test_fit_judge_must_judge_a_scout():
    with pytest.raises(InvalidPlan):
        validate_plan(
            _plan(
                MissionSpec(id="m1", agent="customer_scout", brief={"terms": ["fintech"]}),
                MissionSpec(id="m2", agent="fit_judge", brief={"terms": ["fintech"]}),
            )
        )


def test_founder_plan_keeps_to_the_founders_country():
    goal = {
        "id": "g",
        "journey": "founder",
        "title": "Customers",
        "intent": {
            "customer_types": [
                {
                    "id": "t1",
                    "kind": "company",
                    "name": "Fintech",
                    "description": "d",
                    "signals": ["s"],
                }
            ],
            "where": {"scope": "countries", "countries": ["GB"]},
        },
    }
    plan = validate_plan(default_plan(goal, {}))
    assert plan.missions[0].brief["country"] == "GB"
    worldwide = {**goal, "intent": {**goal["intent"], "where": {"scope": "worldwide"}}}
    assert "country" not in validate_plan(default_plan(worldwide, {})).missions[0].brief


def test_judge_terms_must_overlap_what_the_scouts_searched():
    scout = MissionSpec(id="m1", agent="customer_scout", brief={"terms": ["Clinics", "Healthcare"]})
    with pytest.raises(InvalidPlan):
        validate_plan(
            _plan(
                scout,
                MissionSpec(
                    id="m2", agent="fit_judge", brief={"terms": ["Appointments"]}, after=["m1"]
                ),
            )
        )
    validate_plan(
        _plan(
            scout,
            MissionSpec(
                id="m2", agent="fit_judge", brief={"terms": ["healthcare clinics"]}, after=["m1"]
            ),
        )
    )


async def test_the_planner_reads_what_the_person_asked_for_this_time(monkeypatch):
    from app.journeys.playbooks import default_plan
    from app.planner import planner

    seen: list[str] = []
    goal = {"id": "g", "journey": "job_seeker", "title": "Backend job", "intent": {}}

    class _Model:
        async def ainvoke(self, text):
            seen.append(text)
            return default_plan(goal, {})

    async def resolve(*args, **kwargs):
        from types import SimpleNamespace

        return SimpleNamespace(provider="fake", model="m")

    monkeypatch.setattr(planner, "resolve", resolve)
    monkeypatch.setattr(planner, "structured", lambda choice, schema: _Model())

    _, by = await make_plan(
        uuid.uuid4(), goal, {}, NoUserKeys(), request="10 more companies like Ledgerline"
    )

    assert by == "fake:m" and "10 more companies like Ledgerline" in seen[0]


def test_the_plan_is_shown_before_it_runs_with_who_feeds_whom():
    from app.runs.service import plan_ready

    goal = {"id": "g", "journey": "job_seeker", "title": "Backend job", "intent": {}}
    plan = validate_plan(default_plan(goal, {"target_roles": ["Backend Engineer"]}))
    event = plan_ready("p-1", plan, "gemini:gemini-3.5-flash")

    assert event.type == "plan.ready" and event.planned_by == "gemini:gemini-3.5-flash"
    first, judge = event.missions[0], event.missions[2]
    assert first["label"] == "Finding open roles in our job index"
    assert "Backend Engineer" in first["brief"]
    assert judge["agent"] == "fit_judge" and judge["after"] == ["m1", "m2"]


@pytest.mark.parametrize(
    ("items", "says"),
    [
        ({"m1": 6, "m3": 3, "m4": 3}, "Saved 3 companies to your goal"),
        ({"m1": 6, "m3": 0, "m4": 0}, "Found 6, but none fit your goal"),
        ({"m1": 0, "m3": 0, "m4": 0}, "Nothing in our data matched"),
    ],
)
def test_the_plan_ends_by_saying_what_it_actually_did(items, says):
    from app.catalog.base import MissionResult
    from app.runs.service import outcome_line

    goal = {"id": "g", "journey": "job_seeker", "title": "Backend job", "intent": {}}
    plan = validate_plan(default_plan(goal, {"target_roles": ["Backend Engineer"]}))
    results = {
        m: MissionResult(items=[{"domain": f"{m}{i}.example"} for i in range(n)], summary="")
        for m, n in items.items()
    }
    assert says in outcome_line(plan, results)


class _SourceDown(FakeSourcing):
    """The job index and the company index both fail to answer."""

    async def search_jobs(self, **kwargs):
        raise RuntimeError("sourcing is down")

    async def search_companies(self, **kwargs):
        raise RuntimeError("sourcing is down")


class _CompaniesDown(FakeSourcing):
    async def search_companies(self, **kwargs):
        raise RuntimeError("sourcing is down")


class _Empty(FakeSourcing):
    async def search_jobs(self, **kwargs):
        return []

    async def search_companies(self, **kwargs):
        return []


async def _run_job_plan(db_session, log, sourcing):
    from app.runs.service import SAVERS, outcome_line, outcome_of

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
        saved_domains=frozenset(),
        sourcing=sourcing,
        api=api,
        plan_id=row.id,
    )  # type: ignore[arg-type]
    results = await run_plan(
        db_session, plan_id=row.id, plan=plan, ctx=ctx, emitter=Emitter(log, f"plan:{row.id}")
    )
    saver_ids = {m.id for m in plan.missions if m.agent in SAVERS}
    return (
        results,
        outcome_of(results, saver_ids, source_ids=_sources(plan)),
        outcome_line(plan, results),
        api,
    )


def _sources(plan):
    return {m.id for m in plan.missions if m.agent.endswith("_scout")}


async def test_a_dead_data_source_is_a_failed_run_not_an_empty_market(db_session, log):
    results, outcome, line, api = await _run_job_plan(db_session, log, _SourceDown())

    # The judge and the saver have nothing real to work on: they fail, not succeed empty.
    assert results["m3"].failed and results["m4"].failed
    assert api.saved == []
    assert outcome == ("failed", "missions_failed")
    assert "did not answer" in line and "Nothing in our data matched" not in line


async def test_one_dead_source_still_judges_the_other_and_says_so(db_session, log):
    results, outcome, line, api = await _run_job_plan(db_session, log, _CompaniesDown())

    assert not results["m3"].failed and api.saved
    assert outcome == ("completed", None)
    assert "Saved" in line and "did not answer" in line


async def test_a_search_that_answers_with_nothing_keeps_the_empty_wording(db_session, log):
    results, outcome, line, api = await _run_job_plan(db_session, log, _Empty())

    assert not any(r.failed for r in results.values())
    assert outcome == ("completed", None)
    assert line == "Nothing in our data matched this search."


async def test_a_planner_failure_is_logged_with_its_cause(caplog, monkeypatch):
    from langchain_core.exceptions import ModelRateLimitError

    async def refuse(*args, **kwargs):
        raise ModelRateLimitError("quota")

    monkeypatch.setattr("app.planner.planner.resolve", refuse)
    goal = {"id": "g", "journey": "founder", "title": "Customers", "intent": {}}

    with caplog.at_level("WARNING"):
        _, planned_by = await make_plan(uuid.uuid4(), goal, {}, NoUserKeys())

    record = next(r for r in caplog.records if r.message == "planner.fallback")
    assert planned_by == "playbook"
    assert record.extra_fields["rate_limited"] is True  # type: ignore[attr-defined]
    assert record.extra_fields["error_class"] == "ModelRateLimitError"  # type: ignore[attr-defined]
