"""Starting and running a goal plan. Starting is fast (a row and a queued
job); the run itself happens in the worker."""

from __future__ import annotations

import logging
import uuid
from typing import Any

from arq.connections import ArqRedis
from sqlalchemy.ext.asyncio import AsyncSession

from app.catalog.base import MissionContext
from app.context import builder
from app.core.deps import build_tools
from app.core.logging import exception_fields
from app.executor.runner import run_plan
from app.memory import repository as memory_repository
from app.planner.planner import make_plan
from app.runs import repository
from app.streaming.emitter import Emitter
from app.streaming.events import PlanFinished
from app.streaming.log import EventLog

logger = logging.getLogger(__name__)


def stream_key(plan_id: uuid.UUID) -> str:
    return f"plan:{plan_id}"


async def start(
    db: AsyncSession,
    arq: ArqRedis,
    *,
    user_id: uuid.UUID,
    goal_id: uuid.UUID,
    run_id: uuid.UUID | None,
    trigger: str,
) -> uuid.UUID:
    plan = await repository.create_plan(
        db,
        user_id=user_id,
        goal_id=goal_id,
        api_run_id=run_id,
        trigger=trigger,
        goal_intent_version=None,
    )
    await db.commit()
    await arq.enqueue_job("run_plan_job", str(plan.id), str(user_id), _job_id=f"plan:{plan.id}")
    return plan.id


async def execute(
    db: AsyncSession, log: EventLog, *, plan_id: uuid.UUID, user_id: uuid.UUID
) -> str:
    """Runs one plan end to end and returns its final status."""
    row = await repository.get_plan(db, user_id=user_id, plan_id=plan_id)
    if row is None or row.status != "pending":
        return "skipped"
    emitter = Emitter(log, stream_key(plan_id))
    tools = build_tools()
    status: str = "failed"
    error_code: str | None = "plan_error"
    try:
        pack = await builder.build(db, tools.api, user_id)
        goal = pack.goal(row.goal_id)
        if goal is None:
            error_code = "goal_not_found"
            raise LookupError("goal not found")
        plan, planner = await make_plan(user_id, goal, pack.profile, tools.keys)
        await repository.start_plan(
            db, user_id=user_id, plan_id=plan_id, plan=plan, planner=planner
        )
        await db.commit()
        ctx = MissionContext(
            user_id=user_id,
            goal=goal,
            profile=pack.profile,
            saved_domains=pack.saved_domains,
            sourcing=tools.sourcing,
            api=tools.api,
            run_id=row.api_run_id,
            plan_id=plan_id,
        )
        results = await run_plan(db, plan_id=plan_id, plan=plan, ctx=ctx, emitter=emitter)
        outcome: dict[str, Any] = {k: r.summary for k, r in results.items()}
        await memory_repository.add_episode(
            db,
            user_id=user_id,
            goal_id=row.goal_id,
            plan_id=plan_id,
            summary="; ".join(f"{k}: {v}" for k, v in outcome.items()),
            outcome=outcome,
        )
        status, error_code = "completed", None
    except Exception as exc:  # noqa: BLE001 - recorded on the plan and the run
        logger.warning("plan.failed", extra={"extra_fields": exception_fields(exc)})
    finally:
        await repository.end_plan(
            db, user_id=user_id, plan_id=plan_id, status=status, error_code=error_code
        )
        await db.commit()
        if row.api_run_id is not None:
            try:
                await tools.api.finish_run(row.api_run_id, user_id, status, error_code)
            except Exception as exc:  # noqa: BLE001 - the stale-run sweep fails it otherwise
                logger.warning(
                    "plan.finish_run_failed", extra={"extra_fields": exception_fields(exc)}
                )
        await emitter.emit(PlanFinished(plan_id=str(plan_id), status=status))
        await tools.aclose()
    return status
