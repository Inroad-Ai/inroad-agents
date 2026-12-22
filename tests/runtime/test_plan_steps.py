"""The Home banner's view of a handed-off run: the plan's missions as steps,
read from its events, for the person the plan belongs to."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

from app.main import app
from app.runs import repository, service
from app.streaming.events import (
    MissionCompleted,
    MissionFailed,
    MissionStarted,
    PlanFinished,
    PlanReady,
)


async def test_a_runs_missions_are_listed_as_steps_for_its_owner_only(api_client, db_session, log):
    user, run = uuid.uuid4(), uuid.uuid4()
    plan = await repository.create_plan(
        db_session,
        user_id=user,
        goal_id=uuid.uuid4(),
        api_run_id=run,
        trigger="run_started",
        goal_intent_version=None,
    )
    await db_session.commit()
    key = service.stream_key(plan.id)
    for event in (
        PlanReady(plan_id=str(plan.id), planned_by="playbook", rationale="", missions=[{}, {}, {}]),
        MissionStarted(mission_id="m1", agent="role_scout", label="Finding open roles"),
        MissionCompleted(
            mission_id="m1",
            agent="role_scout",
            label="Finding open roles",
            summary="19 open roles found",
            duration_ms=5,
        ),
        MissionStarted(mission_id="m2", agent="company_scout", label="Finding companies"),
        MissionFailed(
            mission_id="m2",
            agent="company_scout",
            label="Finding companies",
            reason="mission_error",
            duration_ms=5,
        ),
        MissionStarted(mission_id="m3", agent="fit_judge", label="Checking fit"),
    ):
        await log.append(key, event)
    app.state.event_log = log

    path = f"/v1/plans/by-run/{run}/steps"
    mine = await api_client.get(path, params={"user_id": str(user)})
    other = await api_client.get(path, params={"user_id": str(uuid.uuid4())})

    assert mine.json() == {
        "steps": [
            {"label": "Planning your search", "state": "done", "detail": "3 steps planned"},
            {"label": "Finding open roles", "state": "done", "detail": "19 open roles found"},
            {
                "label": "Finding companies",
                "state": "failed",
                "detail": "Could not finish this part",
            },
            {"label": "Checking fit", "state": "running", "detail": None},
        ]
    }
    assert other.json() == {"steps": []}


async def test_planning_shows_before_the_first_mission(api_client, db_session, log):
    user, run = uuid.uuid4(), uuid.uuid4()
    await repository.create_plan(
        db_session,
        user_id=user,
        goal_id=uuid.uuid4(),
        api_run_id=run,
        trigger="run_started",
        goal_intent_version=None,
    )
    await db_session.commit()
    app.state.event_log = log

    found = await api_client.get(f"/v1/plans/by-run/{run}/steps", params={"user_id": str(user)})

    assert found.json() == {
        "steps": [{"label": "Planning your search", "state": "running", "detail": None}]
    }


async def test_a_goals_newest_plan_is_read_with_its_steps_for_its_owner_only(
    api_client, db_session, log
):
    user, goal = uuid.uuid4(), uuid.uuid4()
    older = await repository.create_plan(
        db_session,
        user_id=user,
        goal_id=goal,
        api_run_id=None,
        trigger="goal_created",
        goal_intent_version=None,
    )
    older.created_at = datetime.now(UTC) - timedelta(minutes=1)  # one test transaction: same now()
    newest = await repository.create_plan(
        db_session,
        user_id=user,
        goal_id=goal,
        api_run_id=None,
        trigger="suggestion",
        goal_intent_version=None,
    )
    await db_session.commit()
    await log.append(
        service.stream_key(newest.id),
        PlanReady(plan_id=str(newest.id), planned_by="playbook", rationale="", missions=[{}]),
    )
    await log.append(
        service.stream_key(newest.id),
        PlanFinished(plan_id=str(newest.id), status="completed", summary="Found 2 schools."),
    )
    app.state.event_log = log

    mine = await api_client.get(f"/v1/goals/{goal}/plan", params={"user_id": str(user)})
    other = await api_client.get(f"/v1/goals/{goal}/plan", params={"user_id": str(uuid.uuid4())})

    assert mine.json()["status"] == "pending"
    assert mine.json()["steps"][0] == {
        "label": "Planning your search",
        "state": "done",
        "detail": "1 steps planned",
    }
    assert mine.json()["summary"] == "Found 2 schools."
    assert other.json() == {"status": "none", "steps": [], "summary": ""}
