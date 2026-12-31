"""A job search agents is asked to start (Ask IntroLee, the daily review) runs
on a match run it opens in inroad-api, so it finds and saves what the fixed
pipeline would and the web reads it in the same place. A search already
running is left alone; an intro-api without the route gets the older plan."""

from __future__ import annotations

import uuid
from datetime import timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import func, update

from app.agents.job_search import agent as job_search
from app.connectors.base import ConnectorUnavailable
from app.llm.registry import NoUserKeys
from app.runs import repository
from app.runs import service as runs_service
from app.runs.models import Plan
from tests.runtime.fakes import FakeApi, FakeSourcing


class _Api(FakeApi):
    def __init__(self, goal_id: uuid.UUID, opens: uuid.UUID | int) -> None:
        super().__init__(goal_id)
        self.opens = opens
        self.opened = 0
        self.stages: list[str] = []

    async def open_job_search_run(self, user_id: uuid.UUID, goal_id: Any) -> uuid.UUID:
        self.opened += 1
        if isinstance(self.opens, int):
            raise ConnectorUnavailable(f"inroad-api answered {self.opens}", status=self.opens)
        return self.opens

    async def start_job_search_stage(self, user_id, goal_id, run_id, stage) -> None:
        assert run_id == self.opens
        self.stages.append(stage)

    async def job_search_stage(self, user_id, goal_id, run_id, stage) -> dict[str, Any]:
        if stage == "search":
            return {"status": "done", "counts": {"candidates": 2}, "preview": []}
        return {"status": "done", "counts": {"saved": 2, "researched": 2}}


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.setattr(job_search, "POLL_SECONDS", 0)


def _tools(monkeypatch, api: _Api) -> None:
    async def aclose() -> None:
        return None

    tools = SimpleNamespace(api=api, sourcing=FakeSourcing(), keys=NoUserKeys(), aclose=aclose)
    monkeypatch.setattr(runs_service, "build_tools", lambda capability: tools)


async def _plan(db, user: uuid.UUID, goal_id: uuid.UUID, run_id: uuid.UUID | None = None) -> Plan:
    plan = await repository.create_plan(
        db,
        user_id=user,
        goal_id=goal_id,
        api_run_id=run_id,
        trigger="ask_inroad",
        goal_intent_version=None,
    )
    await db.commit()
    return plan


async def _finished(log, plan_id: uuid.UUID) -> Any:
    events = await log.read_after(runs_service.stream_key(plan_id), 0)
    return next(e for e in events if e.type == "plan.finished")


async def test_a_chat_job_search_runs_on_a_run_it_opens_in_inroad_api(db_session, log, monkeypatch):
    user, goal_id, run_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    api = _Api(goal_id, run_id)
    _tools(monkeypatch, api)
    plan = await _plan(db_session, user, goal_id)

    status = await runs_service.execute(db_session, log, plan_id=plan.id, user_id=user)

    assert status == "completed" and api.stages == ["search", "save"]
    row = await repository.get_plan(db_session, user_id=user, plan_id=plan.id)
    assert row is not None and row.api_run_id == run_id and row.planner_model == "playbook"
    assert [m["agent"] for m in row.plan["missions"]] == ["job_search", "job_saver"]
    assert api.finished == [(str(run_id), "completed")]
    assert api.saved == []  # inroad-api's own stage saved them, not agents
    assert (await _finished(log, plan.id)).summary.startswith("Saved 2 companies")


async def test_a_search_already_running_is_left_alone(db_session, log, monkeypatch):
    user, goal_id = uuid.uuid4(), uuid.uuid4()
    api = _Api(goal_id, 409)
    _tools(monkeypatch, api)
    plan = await _plan(db_session, user, goal_id)

    assert await runs_service.execute(db_session, log, plan_id=plan.id, user_id=user) == (
        "cancelled"
    )
    row = await repository.get_plan(db_session, user_id=user, plan_id=plan.id)
    assert row is not None and row.error_code == "search_running" and row.api_run_id is None
    assert api.finished == [] and api.stages == []
    assert "already running" in (await _finished(log, plan.id)).summary


async def test_a_second_plan_on_the_same_run_steps_aside(db_session, log, monkeypatch):
    """inroad-api hands back its running run, so the plan already on it keeps it."""
    user, goal_id, run_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    api = _Api(goal_id, run_id)
    _tools(monkeypatch, api)
    holder = await _plan(db_session, user, goal_id, run_id)
    # One test transaction gives both plans the same now(); in use each has its own.
    await db_session.execute(
        update(Plan)
        .where(Plan.id == holder.id)
        .values(created_at=func.now() - timedelta(minutes=1))
    )
    second = await _plan(db_session, user, goal_id)

    assert await runs_service.execute(db_session, log, plan_id=second.id, user_id=user) == (
        "cancelled"
    )
    row = await repository.get_plan(db_session, user_id=user, plan_id=second.id)
    assert row is not None and row.api_run_id is None
    assert api.finished == [] and api.stages == []
    held = await repository.get_plan(db_session, user_id=user, plan_id=holder.id)
    assert held is not None and held.api_run_id == run_id


async def test_a_plan_that_died_pending_does_not_hold_the_run(db_session, log, monkeypatch):
    user, goal_id, run_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    api = _Api(goal_id, run_id)
    _tools(monkeypatch, api)
    dead = await _plan(db_session, user, goal_id, run_id)
    await db_session.execute(
        update(Plan).where(Plan.id == dead.id).values(created_at=func.now() - timedelta(hours=1))
    )
    plan = await _plan(db_session, user, goal_id)

    assert await runs_service.execute(db_session, log, plan_id=plan.id, user_id=user) == (
        "completed"
    )
    assert api.finished == [(str(run_id), "completed")]


async def test_a_goal_that_cannot_search_says_so(db_session, log, monkeypatch):
    user, goal_id = uuid.uuid4(), uuid.uuid4()
    api = _Api(goal_id, 422)
    _tools(monkeypatch, api)
    plan = await _plan(db_session, user, goal_id)

    assert await runs_service.execute(db_session, log, plan_id=plan.id, user_id=user) == "failed"
    row = await repository.get_plan(db_session, user_id=user, plan_id=plan.id)
    assert row is not None and row.error_code == "goal_cannot_search"
    assert "Resume it" in (await _finished(log, plan.id)).summary
    assert api.finished == [] and api.stages == []


@pytest.mark.parametrize("answer", [404, 503])
async def test_an_inroad_api_that_cannot_open_a_run_gets_the_older_plan(
    db_session, log, monkeypatch, answer
):
    user, goal_id = uuid.uuid4(), uuid.uuid4()
    api = _Api(goal_id, answer)
    _tools(monkeypatch, api)
    plan = await _plan(db_session, user, goal_id)

    assert await runs_service.execute(db_session, log, plan_id=plan.id, user_id=user) == (
        "completed"
    )
    row = await repository.get_plan(db_session, user_id=user, plan_id=plan.id)
    assert row is not None and row.api_run_id is None
    assert [m["agent"] for m in row.plan["missions"]][0] == "role_scout"
    assert api.finished == [] and api.saved


async def test_a_project_request_keeps_its_own_plan(db_session, log, monkeypatch):
    user, goal_id = uuid.uuid4(), uuid.uuid4()
    api = _Api(goal_id, uuid.uuid4())
    _tools(monkeypatch, api)
    plan = await _plan(db_session, user, goal_id)

    await runs_service.execute(
        db_session, log, plan_id=plan.id, user_id=user, request="10 more like acme"
    )
    assert api.opened == 0
