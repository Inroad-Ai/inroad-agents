"""POST /v1/outreach: inroad-api hands one draft run to the Outreach Writer. HTTP only."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, Request, status
from pydantic import BaseModel, Field

from app.core.security.capability import Capability
from app.core.security.dependencies import caller_for
from app.core.security.service_auth import ServiceScope

router = APIRouter(prefix="/v1/outreach", tags=["outreach"])


class OutreachCreate(BaseModel):
    user_id: uuid.UUID
    goal_id: uuid.UUID
    person_id: uuid.UUID
    sequence_index: int = Field(ge=0, le=5)
    run_id: uuid.UUID
    angle: str = Field(default="", max_length=500)
    hold: bool = False
    capability: str | None = Field(default=None, max_length=100)


@router.post(
    "",
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(caller_for(ServiceScope.PLANS_WRITE))],
)
async def create_outreach(body: OutreachCreate, request: Request) -> dict[str, str]:
    await request.app.state.arq.enqueue_job(
        "outreach_job",
        str(body.run_id),
        str(body.user_id),
        str(body.goal_id),
        str(body.person_id),
        body.sequence_index,
        body.angle,
        body.hold,
        Capability.wrap(body.capability),
        _job_id=f"outreach:{body.run_id}",
    )
    return {"status": "queued"}
