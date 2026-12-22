"""A job search on inroad-api's own run: the search, then saving and
researching what fit. Each mission starts its stage in inroad-api and follows
it; a failed or unfinished stage fails the mission, so the run never reads as
done when it is not."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from app.agents.job_search import agent as job_search
from app.catalog.base import MissionContext, MissionResult
from app.catalog.plan import InvalidPlan, MissionSpec, PlanSpec, validate_plan
from app.journeys.playbooks import default_plan
from app.planner import planner
from app.runs.service import outcome_line, outcome_of


class _Api:
    def __init__(self, outcomes: dict[str, list[dict[str, Any]]]) -> None:
        self.outcomes = outcomes
        self.started: list[str] = []
        self.polls = 0

    async def start_job_search_stage(self, user_id, goal_id, run_id, stage):
        self.started.append(stage)

    async def job_search_stage(self, user_id, goal_id, run_id, stage):
        self.polls += 1
        answers = self.outcomes[stage]
        return answers.pop(0) if len(answers) > 1 else answers[0]


def _ctx(api: _Api, *, no_run: bool = False) -> MissionContext:
    return MissionContext(
        user_id=uuid.uuid4(),
        goal={"id": str(uuid.uuid4()), "journey": "job_seeker"},
        profile={},
        saved_domains=frozenset(),
        sourcing=None,  # type: ignore[arg-type]
        api=api,  # type: ignore[arg-type]
        run_id=None if no_run else uuid.uuid4(),
    )


SEARCHED = {
    "status": "done",
    "counts": {"candidates": 3},
    "preview": [
        {"domain": "wardline.example", "role": "ICU Nurse", "fit_score": 81},
        {"role": "no domain, dropped"},
    ],
}
SAVED = {"status": "done", "counts": {"saved": 3, "researched": 2}}


async def test_the_search_then_the_save_are_started_followed_and_summed_up(monkeypatch):
    monkeypatch.setattr(job_search, "POLL_SECONDS", 0)
    api = _Api({"search": [{"status": "running"}, SEARCHED], "save": [SAVED]})
    ctx = _ctx(api)

    search = await job_search.JOB_SEARCH.run(ctx, job_search.Brief(), [])
    saved = await job_search.JOB_SAVER.run(ctx, job_search.Brief(), [])

    # Saving checks the search ended first.
    assert api.started == ["search", "save"] and api.polls == 4
    assert search.summary == "3 companies fit your search" and search.extra == {"candidates": 3}
    assert search.items == [{"domain": "wardline.example", "role": "ICU Nurse"}]
    assert saved.summary == "3 companies saved, 2 researched"
    assert not search.failed and not saved.failed


async def test_a_failed_or_unfinished_stage_fails_its_mission(monkeypatch):
    monkeypatch.setattr(job_search, "POLL_SECONDS", 0)
    failed = _Api({"search": [{"status": "failed", "error": "no_target_roles"}], "save": [SAVED]})
    assert (await job_search.JOB_SEARCH.run(_ctx(failed), job_search.Brief(), [])).failed

    monkeypatch.setattr(job_search, "WAIT_SECONDS", {"search": 0, "save": 0})
    stuck = _Api({"search": [{"status": "running"}], "save": [{"status": "running"}]})
    assert (await job_search.JOB_SEARCH.run(_ctx(stuck), job_search.Brief(), [])).failed
    saver = await job_search.JOB_SAVER.run(_ctx(stuck), job_search.Brief(), [])
    assert saver.failed and stuck.started == ["search"]  # never saves over a running search

    searched = _Api({"search": [SEARCHED], "save": [{"status": "running"}]})
    assert (await job_search.JOB_SAVER.run(_ctx(searched), job_search.Brief(), [])).failed
    assert searched.started == ["save"]
    assert outcome_of({"m1": MissionResult([], "ok"), "m2": saver}, {"m2"}) == (
        "failed",
        "save_failed",
    )


async def test_without_a_run_nothing_is_started():
    api = _Api({"search": [SEARCHED], "save": [SAVED]})
    ctx = _ctx(api, no_run=True)
    assert (await job_search.JOB_SEARCH.run(ctx, job_search.Brief(), [])).failed
    assert (await job_search.JOB_SAVER.run(ctx, job_search.Brief(), [])).failed
    assert api.started == []


def test_the_stage_waits_fit_inside_the_plan_job_limit():
    from app.jobs.worker import WorkerSettings

    assert sum(job_search.WAIT_SECONDS.values()) < WorkerSettings.job_timeout


GOAL = {"id": "g", "journey": "job_seeker", "title": "ICU nurse", "intent": {}}


def test_a_handed_off_job_search_plans_the_api_stages():
    plan = default_plan(GOAL, {}, handed_off=True)
    assert [m.agent for m in plan.missions] == ["job_search", "job_saver"]
    assert plan.missions[1].after == ["m1"]
    assert [m.agent for m in default_plan(GOAL, {}).missions][0] == "role_scout"


async def test_the_planner_never_replans_a_handed_off_job_search(monkeypatch):
    async def no_model(*args, **kwargs):
        raise AssertionError("the model must not be asked")

    monkeypatch.setattr(planner, "resolve", no_model)
    plan, by = await planner.make_plan(uuid.uuid4(), GOAL, {}, None, handed_off=True)  # type: ignore[arg-type]
    assert by == "playbook" and [m.agent for m in plan.missions] == ["job_search", "job_saver"]


def test_only_a_handed_off_plan_may_use_the_job_search_stages():
    planned = PlanSpec(missions=[MissionSpec(id="m1", agent="job_search", brief={})])
    with pytest.raises(InvalidPlan):
        validate_plan(planned)
    assert validate_plan(planned, allow_handoff_only=True) is planned


def _line(search: MissionResult | None, saver: MissionResult | None) -> str:
    plan = default_plan(GOAL, {}, handed_off=True)
    results = {k: r for k, r in (("m1", search), ("m2", saver)) if r is not None}
    return outcome_line(plan, results)


def test_the_outcome_line_reads_the_api_counts():
    found = MissionResult([], "", extra={"candidates": 3})
    assert _line(found, MissionResult([], "", extra={"saved": 1})).startswith("Saved 1 company ")
    assert _line(found, MissionResult([], "", extra={"saved": 0})) == (
        "Nothing new fit your goal this time."
    )
    nothing = MissionResult([], "", extra={"candidates": 0})
    assert _line(nothing, None) == "Nothing new fit your goal this time."
    assert "did not finish" in _line(MissionResult([], "", failed=True), None)
    assert "did not finish" in _line(found, None)
    assert "did not finish" in _line(found, MissionResult([], "", failed=True))
