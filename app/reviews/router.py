from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Depends, Request, status
from pydantic import BaseModel, Field

from app.core.security.capability import Capability
from app.core.security.dependencies import caller_for
from app.core.security.service_auth import ServiceScope

router = APIRouter(prefix="/v1/reviews", tags=["reviews"])


class ReviewCreate(BaseModel):
    user_id: uuid.UUID
    capability: str | None = Field(default=None, max_length=100)
    # Spreads a large user base over the window instead of one burst of model calls.
    delay_seconds: int = Field(default=0, ge=0, le=3600)


@router.post(
    "",
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(caller_for(ServiceScope.PLANS_WRITE))],
)
async def create_review(body: ReviewCreate, request: Request) -> dict[str, str]:
    # One review per person per day, however often inroad-api's cron fires.
    job_id = f"review:{body.user_id}:{datetime.now(UTC).date().isoformat()}"
    await request.app.state.arq.enqueue_job(
        "daily_review_job",
        str(body.user_id),
        Capability.wrap(body.capability),
        _job_id=job_id,
        _defer_by=timedelta(seconds=body.delay_seconds) if body.delay_seconds else None,
    )
    return {"status": "queued"}
