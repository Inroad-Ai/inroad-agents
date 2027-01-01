"""Read-only schedule metadata for the same callers as agent observability."""

from arq import ArqRedis
from fastapi import APIRouter, Depends, Request
from redis.exceptions import RedisError

from app.core.errors import AppError
from app.core.security.service_auth import ServiceScope, require_service_caller
from app.core.settings import settings
from app.jobs.scheduled import ScheduledJobsOut, read
from app.observability.config import config

router = APIRouter(
    prefix="/admin/v1",
    tags=["admin"],
    dependencies=[
        Depends(
            require_service_caller(
                ServiceScope.OBSERVABILITY_READ, lambda: config.observability_callers
            )
        )
    ],
)


@router.get("/scheduled-jobs", response_model=ScheduledJobsOut)
async def scheduled_jobs(request: Request) -> ScheduledJobsOut:
    redis: ArqRedis = request.app.state.arq
    try:
        return await read(redis, service="inroad-agents", queue=settings.arq_queue_name)
    except (RedisError, OSError, TimeoutError, ValueError):
        raise AppError(
            "schedule_unavailable", "Scheduled job data could not be read.", status_code=503
        ) from None
