"""arq worker entrypoint: `arq app.jobs.worker.WorkerSettings`. Its own
process, not started by the API, so it configures its own logging."""

from __future__ import annotations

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
from app.jobs.tailor import tailor_job


async def _on_startup(ctx: dict[str, Any]) -> None:
    configure_logging()


class WorkerSettings:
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
    redis_settings = RedisSettings.from_dsn(settings.redis_url)
    queue_name = settings.arq_queue_name
