from __future__ import annotations

import uuid
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, Request, status
from pydantic import BaseModel, Field

from app.core.security.dependencies import caller_for
from app.core.security.service_auth import ServiceScope

router = APIRouter(prefix="/v1/reviews", tags=["reviews"])


class ReviewCreate(BaseModel):
    user_id: uuid.UUID
    capability: str | None = Field(default=None, max_length=100)


@router.post(
    "",
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(caller_for(ServiceScope.PLANS_WRITE))],
)
async def create_review(body: ReviewCreate, request: Request) -> dict[str, str]:
    # One review per person per day, however often inroad-api's cron fires.
    job_id = f"review:{body.user_id}:{datetime.now(UTC).date().isoformat()}"
    await request.app.state.arq.enqueue_job(
        "daily_review_job", str(body.user_id), body.capability, _job_id=job_id
    )
    return {"status": "queued"}
