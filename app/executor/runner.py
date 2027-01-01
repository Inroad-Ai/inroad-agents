"""Runs a validated plan: missions in dependency waves, each wave in
parallel, every mission emitting live start and end events and saving its
result as an artifact the next missions read by id."""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import replace
from functools import partial

from sqlalchemy.ext.asyncio import AsyncSession

from app.catalog.base import MissionContext, MissionResult
from app.catalog.plan import MissionSpec, PlanSpec
from app.catalog.registry import CATALOG
from app.core.logging import exception_fields
from app.observability.recorder import skipped, step
from app.runs import repository
from app.streaming.emitter import Emitter

logger = logging.getLogger(__name__)


def _waves(plan: PlanSpec) -> list[list[MissionSpec]]:
    done: set[str] = set()
    remaining = list(plan.missions)
    waves = []
    while remaining:
        ready = [m for m in remaining if set(m.after) <= done]
        waves.append(ready)
        done |= {m.id for m in ready}
        remaining = [m for m in remaining if m.id not in done]
    return waves


async def run_plan(
    db: AsyncSession,
    *,
    plan_id: uuid.UUID,
    plan: PlanSpec,
    ctx: MissionContext,
    emitter: Emitter,
) -> dict[str, MissionResult]:
    results: dict[str, MissionResult] = {}
    row_ids = await repository.create_missions(db, plan_id=plan_id, user_id=ctx.user_id, plan=plan)
    await db.commit()

    async def one(mission: MissionSpec) -> None:
        agent = CATALOG[mission.agent]
        brief = agent.brief_model.model_validate(mission.brief)
        if mission.after and all(results[dep].failed for dep in mission.after if dep in results):
            # Nothing real came in: running on empty input would report success on no data.
            results[mission.id] = MissionResult(
                items=[], summary="An earlier step did not finish", failed=True
            )
            skipped("agent", agent.name, mission_id=mission.id, reason="an earlier step failed")
            return
        inputs = [item for dep in mission.after for item in results[dep].items if dep in results]
        try:
            async with (
                emitter.mission(mission.id, agent.name, agent.step_label(brief)) as progress,
                step("agent", agent.name, input=mission.brief, mission_id=mission.id) as record,
            ):
                watched = replace(ctx, on_found=partial(emitter.found, mission.id))
                result = await agent.run(watched, brief, inputs)
                progress.done(result.summary, result.sources)
                record.output = {
                    "summary": result.summary,
                    "sources": result.sources,
                    "items": result.items,
                    "extra": result.extra,
                }
                record.failed = "mission_failed" if result.failed else None
            results[mission.id] = result
        except Exception as exc:  # noqa: BLE001 - one failed mission is recorded, the plan goes on
            logger.warning("mission.failed", extra={"extra_fields": exception_fields(exc)})
            results[mission.id] = MissionResult(items=[], summary="failed", failed=True)

    for wave in _waves(plan):
        await asyncio.gather(*(one(m) for m in wave))
        for mission in wave:
            result = results[mission.id]
            status = "failed" if result.failed else "completed"
            await repository.finish_mission(
                db,
                user_id=ctx.user_id,
                mission_id=row_ids[mission.id],
                plan_id=plan_id,
                agent=mission.agent,
                status=status,
                items=result.items,
                extra=result.extra,
            )
        await db.commit()
    return results
