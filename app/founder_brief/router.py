from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request, status
from pydantic import BaseModel, Field

from app.core.security.capability import Capability
from app.core.security.dependencies import caller_for
from app.core.security.service_auth import ServiceScope
from app.founder_brief import service

router = APIRouter(prefix="/v1/founder-brief", tags=["founder-brief"])


class BriefCreate(BaseModel):
    user_id: uuid.UUID
    goal_id: uuid.UUID
    capability: str | None = Field(default=None, max_length=100)


@router.post(
    "",
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(caller_for(ServiceScope.PLANS_WRITE))],
)
async def start(body: BriefCreate, request: Request) -> dict[str, str]:
    job_id = uuid.uuid4().hex
    await service.queued(request.app.state.redis, job_id=job_id, user_id=body.user_id)
    await request.app.state.arq.enqueue_job(
        "founder_brief_job",
        job_id,
        str(body.user_id),
        str(body.goal_id),
        Capability.wrap(body.capability),
        _job_id=f"founder-brief:{job_id}",
    )
    return {"job_id": job_id, "status": "running"}


@router.get("/latest", dependencies=[Depends(caller_for(ServiceScope.PLANS_READ))])
async def latest(
    request: Request, user_id: uuid.UUID = Query(...), goal_id: uuid.UUID = Query(...)
) -> dict[str, object]:
    found = await service.latest(request.app.state.redis, user_id=user_id, goal_id=goal_id)
    if found is None:
        raise HTTPException(status_code=404, detail="Not found")
    return found


@router.get("/{job_id}", dependencies=[Depends(caller_for(ServiceScope.PLANS_READ))])
async def read(
    request: Request,
    job_id: str = Path(..., pattern=r"^[0-9a-f]{32}$"),
    user_id: uuid.UUID = Query(...),
) -> dict[str, object]:
    found = await service.read(request.app.state.redis, job_id=job_id, user_id=user_id)
    if found is None:
        raise HTTPException(status_code=404, detail="Not found")
    return {"job_id": job_id, **found}
