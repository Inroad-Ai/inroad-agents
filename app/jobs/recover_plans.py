"""Cron: plans whose worker died keep status `running` forever unless someone
fails them; their lease says when to give up."""

from __future__ import annotations

import logging
from typing import Any

from arq.cron import CronJob, cron

from app.core.database import async_session_factory
from app.runs import repository

logger = logging.getLogger(__name__)

JOB_ID = "agents-recover-plans"


async def recover_plans(ctx: dict[str, Any]) -> int:
    async with async_session_factory() as db:
        count = await repository.expire_running_plans(db)
        await db.commit()
    if count:
        logger.info("recover_plans.abandoned", extra={"extra_fields": {"plans": count}})
    return count


def cron_job() -> CronJob:
    return cron(
        recover_plans,
        minute=set(range(0, 60, 5)),
        run_at_startup=True,
        unique=True,
        job_id=JOB_ID,
        timeout=120,
    )
