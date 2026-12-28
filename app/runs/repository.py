"""The only SQL for plans, missions and artifacts."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import and_, delete, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.catalog.plan import PlanSpec
from app.runs.models import Artifact, Mission, Plan

LEASE = timedelta(minutes=25)


async def delete_for_user(db: AsyncSession, user_id: uuid.UUID) -> int:
    deleted = 0
    for model in (Artifact, Mission, Plan):
        result = await db.execute(delete(model).where(model.user_id == user_id))
        deleted += result.rowcount or 0  # type: ignore[attr-defined]
    return deleted


async def expire_running_plans(db: AsyncSession) -> int:
    """Fails running plans whose lease passed (by the database clock, one clock
    for every worker), and their running missions. Returns how many plans."""
    expired = (
        await db.scalars(
            update(Plan)
            .where(Plan.status == "running", Plan.lease_expires_at < func.clock_timestamp())
            .values(status="failed", error_code="abandoned", finished_at=func.clock_timestamp())
            .returning(Plan.id)
        )
    ).all()
    if expired:
        await db.execute(
            update(Mission)
            .where(Mission.plan_id.in_(expired), Mission.status == "running")
            .values(status="failed", error_code="abandoned", finished_at=func.clock_timestamp())
        )
    return len(expired)


async def create_plan(
    db: AsyncSession,
    *,
    user_id: uuid.UUID,
    goal_id: uuid.UUID | None,
    api_run_id: uuid.UUID | None,
    trigger: str,
    goal_intent_version: int | None,
) -> Plan:
    plan = Plan(
        user_id=user_id,
        goal_id=goal_id,
        api_run_id=api_run_id,
        trigger=trigger,
        goal_intent_version=goal_intent_version,
    )
    db.add(plan)
    await db.flush()
    return plan


async def get_plan(db: AsyncSession, *, user_id: uuid.UUID, plan_id: uuid.UUID) -> Plan | None:
    return await db.scalar(select(Plan).where(Plan.user_id == user_id, Plan.id == plan_id))


async def plan_for_run(db: AsyncSession, *, user_id: uuid.UUID, run_id: uuid.UUID) -> Plan | None:
    """The newest plan made for an inroad-api run."""
    return await db.scalar(
        select(Plan)
        .where(Plan.user_id == user_id, Plan.api_run_id == run_id)
        .order_by(Plan.created_at.desc())
        .limit(1)
    )


async def latest_plan_for_goal(
    db: AsyncSession, *, user_id: uuid.UUID, goal_id: uuid.UUID
) -> Plan | None:
    return await db.scalar(
        select(Plan)
        .where(Plan.user_id == user_id, Plan.goal_id == goal_id)
        .order_by(Plan.created_at.desc())
        .limit(1)
    )


async def set_api_run(
    db: AsyncSession, *, user_id: uuid.UUID, plan_id: uuid.UUID, run_id: uuid.UUID | None
) -> None:
    await db.execute(
        update(Plan).where(Plan.user_id == user_id, Plan.id == plan_id).values(api_run_id=run_id)
    )


async def claim_api_run(
    db: AsyncSession, *, user_id: uuid.UUID, plan_id: uuid.UUID, run_id: uuid.UUID
) -> bool:
    """Puts an inroad-api run on this plan unless another live plan holds it.
    The lock lasts until the caller commits, so two plans never both claim
    it. A pending plan older than a lease has died and no longer holds it."""
    await db.execute(select(func.pg_advisory_xact_lock(func.hashtextextended(str(run_id), 0))))
    held = await db.scalar(
        select(Plan.id)
        .where(
            Plan.user_id == user_id,
            Plan.api_run_id == run_id,
            Plan.id != plan_id,
            or_(
                Plan.status == "running",
                and_(Plan.status == "pending", Plan.created_at > func.now() - LEASE),
            ),
        )
        .limit(1)
    )
    if held is not None:
        return False
    await set_api_run(db, user_id=user_id, plan_id=plan_id, run_id=run_id)
    return True


async def start_plan(
    db: AsyncSession, *, user_id: uuid.UUID, plan_id: uuid.UUID, plan: PlanSpec, planner: str
) -> bool:
    """False when the plan was cancelled while it was being planned."""
    result = await db.execute(
        update(Plan)
        .where(Plan.user_id == user_id, Plan.id == plan_id, Plan.status == "pending")
        .values(
            status="running",
            plan=plan.model_dump(),
            planner_model=planner,
            lease_expires_at=func.clock_timestamp() + LEASE,
        )
    )
    return bool(result.rowcount)  # type: ignore[attr-defined]


async def cancel_goal_plans(db: AsyncSession, *, user_id: uuid.UUID, goal_id: uuid.UUID) -> int:
    """Cancels the goal's plans not yet finished. A pending one is skipped by its job; a
    running one stops before its next round, and its end does not overwrite this."""
    result = await db.execute(
        update(Plan)
        .where(
            Plan.user_id == user_id,
            Plan.goal_id == goal_id,
            Plan.status.in_(("pending", "running")),
        )
        .values(status="cancelled", error_code="goal_changed", finished_at=func.clock_timestamp())
    )
    return result.rowcount or 0  # type: ignore[attr-defined]


async def is_cancelled(db: AsyncSession, *, user_id: uuid.UUID, plan_id: uuid.UUID) -> bool:
    status = await db.scalar(select(Plan.status).where(Plan.user_id == user_id, Plan.id == plan_id))
    return status == "cancelled"


async def end_plan(
    db: AsyncSession, *, user_id: uuid.UUID, plan_id: uuid.UUID, status: str, error_code: str | None
) -> None:
    await db.execute(
        update(Plan)
        .where(Plan.user_id == user_id, Plan.id == plan_id, Plan.status != "cancelled")
        .values(status=status, error_code=error_code, finished_at=func.clock_timestamp())
    )


async def create_missions(
    db: AsyncSession, *, plan_id: uuid.UUID, user_id: uuid.UUID, plan: PlanSpec
) -> dict[str, uuid.UUID]:
    rows = {
        m.id: Mission(
            user_id=user_id,
            plan_id=plan_id,
            agent=m.agent,
            brief=m.brief,
            after=m.after,
            status="running",
        )
        for m in plan.missions
    }
    db.add_all(rows.values())
    await db.flush()
    return {key: row.id for key, row in rows.items()}


async def finish_mission(
    db: AsyncSession,
    *,
    user_id: uuid.UUID,
    mission_id: uuid.UUID,
    plan_id: uuid.UUID,
    agent: str,
    status: str,
    items: list[dict[str, Any]],
    extra: dict[str, Any] | None = None,
) -> None:
    artifact = Artifact(
        user_id=user_id,
        plan_id=plan_id,
        kind=f"{agent}_result",
        payload={"items": items, **(extra or {})},
        sources=[i.get("source") for i in items if i.get("source")],
        produced_by=agent,
    )
    db.add(artifact)
    await db.flush()
    await db.execute(
        update(Mission)
        .where(Mission.user_id == user_id, Mission.id == mission_id)
        .values(
            status=status,
            output_artifact_ids=[artifact.id],
            finished_at=func.clock_timestamp(),
        )
    )


async def latest_payload(
    db: AsyncSession, *, user_id: uuid.UUID, plan_id: uuid.UUID, agent: str
) -> dict[str, Any]:
    artifact = await db.scalar(
        select(Artifact)
        .where(
            Artifact.user_id == user_id, Artifact.plan_id == plan_id, Artifact.produced_by == agent
        )
        .order_by(Artifact.created_at.desc())
        .limit(1)
    )
    return dict(artifact.payload) if artifact else {}


async def latest_items(
    db: AsyncSession, *, user_id: uuid.UUID, plan_id: uuid.UUID, agent: str
) -> list[dict[str, Any]]:
    payload = await latest_payload(db, user_id=user_id, plan_id=plan_id, agent=agent)
    return list(payload.get("items", []))


async def latest_findings(
    db: AsyncSession, *, user_id: uuid.UUID, goal_id: uuid.UUID, agent: str
) -> list[dict[str, Any]]:
    """What `agent` found in the goal's newest plan where it found anything, so an earlier
    run's findings stay until a newer one has its own."""
    found = (
        select(Artifact.plan_id)
        .join(Plan, Plan.id == Artifact.plan_id)
        .where(
            Artifact.user_id == user_id,
            Plan.user_id == user_id,
            Plan.goal_id == goal_id,
            Artifact.produced_by == agent,
            func.jsonb_array_length(Artifact.payload["items"]) > 0,
        )
        .order_by(Plan.created_at.desc())
        .limit(1)
        .scalar_subquery()
    )
    payloads = await db.scalars(
        select(Artifact.payload)
        .where(
            Artifact.user_id == user_id, Artifact.plan_id == found, Artifact.produced_by == agent
        )
        .order_by(Artifact.created_at)
    )
    return [item for payload in payloads for item in payload["items"]]


async def latest_plan_at(
    db: AsyncSession, *, user_id: uuid.UUID, goal_id: uuid.UUID
) -> datetime | None:
    return await db.scalar(
        select(func.max(Plan.created_at)).where(Plan.user_id == user_id, Plan.goal_id == goal_id)
    )
