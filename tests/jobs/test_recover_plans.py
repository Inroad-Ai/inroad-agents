"""A running plan whose lease ran out (worker crashed or was killed) is
failed as abandoned, with its running missions; nothing else is touched."""

from __future__ import annotations

import uuid
from datetime import timedelta

from sqlalchemy import select

from app.core.database import db_clock
from app.runs import repository
from app.runs.models import Mission, Plan


async def _plan(db, status: str, lease_delta: timedelta | None) -> Plan:
    now = await db_clock(db)
    plan = Plan(
        user_id=uuid.uuid4(),
        trigger="test",
        status=status,
        lease_expires_at=None if lease_delta is None else now + lease_delta,
    )
    db.add(plan)
    await db.flush()
    return plan


async def test_expired_running_plan_is_abandoned(db_session):
    plan = await _plan(db_session, "running", timedelta(minutes=-1))
    assert await repository.expire_running_plans(db_session) == 1
    await db_session.refresh(plan)
    assert (plan.status, plan.error_code) == ("failed", "abandoned")
    assert plan.finished_at is not None


async def test_unexpired_and_finished_plans_untouched(db_session):
    live = await _plan(db_session, "running", timedelta(minutes=5))
    done = await _plan(db_session, "completed", timedelta(minutes=-5))
    assert await repository.expire_running_plans(db_session) == 0
    await db_session.refresh(live)
    await db_session.refresh(done)
    assert (live.status, done.status) == ("running", "completed")


async def test_missions_of_abandoned_plan_fail(db_session):
    plan = await _plan(db_session, "running", timedelta(minutes=-1))
    running = Mission(user_id=plan.user_id, plan_id=plan.id, agent="a", status="running")
    finished = Mission(user_id=plan.user_id, plan_id=plan.id, agent="b", status="completed")
    db_session.add_all([running, finished])
    await db_session.flush()

    await repository.expire_running_plans(db_session)

    statuses = dict(
        (
            await db_session.execute(
                select(Mission.agent, Mission.status).where(Mission.plan_id == plan.id)
            )
        ).all()
    )
    assert statuses == {"a": "failed", "b": "completed"}
