"""arq worker entrypoint: `arq app.jobs.worker.WorkerSettings`. Its own
process, not started by the API, so it configures its own logging."""

from __future__ import annotations

from datetime import UTC
from typing import Any

from arq.connections import RedisSettings

from app.core.logging import configure_logging
from app.core.settings import settings
from app.jobs.daily_review import daily_review_job
from app.jobs.delete_old_conversations import cron_job as delete_old_conversations_cron
from app.jobs.founder_brief import founder_brief_job
from app.jobs.industry import industry_job
from app.jobs.outreach import outreach_job
from app.jobs.recover_plans import cron_job, recover_plans
from app.jobs.run_plan import run_plan_job
from app.jobs.run_project import cron_job as requeue_projects_cron
from app.jobs.run_project import run_project_job
from app.jobs.scheduled import ScheduledJob, configure
from app.jobs.scheduled import startup as start_scheduled_recording
from app.jobs.tailor import tailor_job
from app.observability.writer import writer as observability_writer


async def _on_startup(ctx: dict[str, Any]) -> None:
    configure_logging()
    ctx.update(scheduled_service="inroad-agents", scheduled_queue=settings.arq_queue_name)
    await start_scheduled_recording(ctx, WorkerSettings.schedule_catalog)


async def _on_shutdown(ctx: dict[str, Any]) -> None:
    # Send what is still queued of the agent record.
    await observability_writer.aclose()


class WorkerSettings:
    schedule_catalog: list[ScheduledJob]
    functions = [
        recover_plans,
        run_plan_job,
        daily_review_job,
        run_project_job,
        tailor_job,
        outreach_job,
        founder_brief_job,
        industry_job,
    ]
    # A plan's lease is 25 minutes (app/runs/repository.py); the job may not outlive it.
    job_timeout = 25 * 60
    cron_jobs = [cron_job(), delete_old_conversations_cron(), requeue_projects_cron()]
    on_startup = _on_startup
    on_shutdown = _on_shutdown
    redis_settings = RedisSettings.from_dsn(settings.redis_url)
    queue_name = settings.arq_queue_name
    timezone = UTC
    health_check_interval = 60


WorkerSettings.schedule_catalog = configure(
    WorkerSettings.cron_jobs,
    service="inroad-agents",
    queue=settings.arq_queue_name,
    settings=settings,
    default_timeout=WorkerSettings.job_timeout,
    descriptions={
        "recover_plans": ("Recover agent plans", "Finish plans whose worker lease expired."),
        "requeue_projects": (
            "Resume agent projects",
            "Requeue running projects after a worker restart.",
        ),
        "delete_old_conversations": (
            "Delete old conversations",
            "Erase conversations and chat history unused for 30 days.",
        ),
    },
)
