"""Starting and running a goal plan. Starting is fast (a row and a queued
job); the run itself happens in the worker."""

from __future__ import annotations

import logging
import uuid
from typing import Any

from arq.connections import ArqRedis
from sqlalchemy.ext.asyncio import AsyncSession

from app.catalog.base import MissionContext, MissionResult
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
    capability: str | None,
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
    await arq.enqueue_job(
        "run_plan_job", str(plan.id), str(user_id), capability, _job_id=f"plan:{plan.id}"
    )
    return plan.id


def outcome_of(results: dict[str, MissionResult], saver_ids: set[str]) -> tuple[str, str | None]:
    """A plan whose missions all failed, or whose save failed, did not work."""
    if not results or all(r.failed for r in results.values()):
        return "failed", "missions_failed"
    if any(results[k].failed for k in saver_ids if k in results):
        return "failed", "save_failed"
    return "completed", None


async def _quietly(step: str, fn: Any) -> None:
    """Each clean-up step on its own: one failing never skips the rest."""
    try:
        await fn()
    except Exception as exc:  # noqa: BLE001 - logged; the stale-run sweeps are the backstop
        logger.warning(f"plan.cleanup_failed.{step}", extra={"extra_fields": exception_fields(exc)})


async def execute(
    db: AsyncSession,
    log: EventLog,
    *,
    plan_id: uuid.UUID,
    user_id: uuid.UUID,
    capability: str | None = None,
    request: str | None = None,
) -> str:
    """Runs one plan end to end and returns its final status."""
    row = await repository.get_plan(db, user_id=user_id, plan_id=plan_id)
    if row is None or row.status != "pending":
        return "skipped"
    api_run_id, goal_id = row.api_run_id, row.goal_id
    emitter = Emitter(log, stream_key(plan_id))
    tools = build_tools(capability)
    status: str = "failed"
    error_code: str | None = "plan_error"
    try:
        pack = await builder.build(db, tools.api, user_id)
        goal = pack.goal(goal_id)
        if goal is None:
            error_code = "goal_not_found"
            raise LookupError("goal not found")
        plan, planner = await make_plan(user_id, goal, pack.profile, tools.keys, request=request)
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
            run_id=api_run_id,
            plan_id=plan_id,
        )
        results = await run_plan(db, plan_id=plan_id, plan=plan, ctx=ctx, emitter=emitter)
        status, error_code = outcome_of(
            results, {m.id for m in plan.missions if m.agent == "match_saver"}
        )
        summaries = {k: r.summary for k, r in results.items()}
        await memory_repository.add_episode(
            db,
            user_id=user_id,
            goal_id=goal_id,
            plan_id=plan_id,
            summary="; ".join(f"{k}: {v}" for k, v in summaries.items()),
            outcome={"status": status, **summaries},
        )
    except Exception as exc:  # noqa: BLE001 - recorded on the plan and the run
        logger.warning("plan.failed", extra={"extra_fields": exception_fields(exc)})
        # A failed statement aborts the session; without this every write below fails too.
        await _quietly("rollback", db.rollback)
    finally:

        async def end() -> None:
            await repository.end_plan(
                db, user_id=user_id, plan_id=plan_id, status=status, error_code=error_code
            )
            await db.commit()

        await _quietly("end_plan", end)
        if api_run_id is not None:
            run_id = api_run_id
            await _quietly(
                "finish_run",
                lambda: tools.api.finish_run(run_id, user_id, status, error_code),
            )
        await _quietly(
            "emit", lambda: emitter.emit(PlanFinished(plan_id=str(plan_id), status=status))
        )
        await _quietly("close", tools.aclose)
    return status
