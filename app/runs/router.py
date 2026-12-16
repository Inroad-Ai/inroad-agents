from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.core.security.dependencies import caller_for
from app.core.security.service_auth import ServiceScope
from app.runs import repository, service
from app.runs.schemas import PlanCreate, PlanCreated
from app.streaming.sse import sse_response, sse_stream

router = APIRouter(prefix="/v1/plans", tags=["plans"])


@router.post(
    "",
    response_model=PlanCreated,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(caller_for(ServiceScope.PLANS_WRITE))],
)
async def create_plan(
    body: PlanCreate, request: Request, db: AsyncSession = Depends(get_db)
) -> PlanCreated:
    plan_id = await service.start(
        db,
        request.app.state.arq,
        user_id=body.user_id,
        goal_id=body.goal_id,
        run_id=body.run_id,
        trigger=body.trigger,
        capability=body.capability,
    )
    return PlanCreated(plan_id=plan_id)


@router.get("/{plan_id}/events", dependencies=[Depends(caller_for(ServiceScope.PLANS_READ))])
async def plan_events(
    plan_id: uuid.UUID,
    request: Request,
    user_id: uuid.UUID = Query(...),
    last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
    db: AsyncSession = Depends(get_db),
) -> StreamingResponse:
    if await repository.get_plan(db, user_id=user_id, plan_id=plan_id) is None:
        raise HTTPException(status_code=404, detail="Plan not found")
    return sse_response(
        sse_stream(request.app.state.event_log, service.stream_key(plan_id), last_event_id)
    )


@router.get("/by-run/{run_id}/steps", dependencies=[Depends(caller_for(ServiceScope.PLANS_READ))])
async def run_steps(
    run_id: uuid.UUID,
    request: Request,
    user_id: uuid.UUID = Query(...),
    db: AsyncSession = Depends(get_db),
) -> dict[str, list[dict[str, object]]]:
    """What the plan for an inroad-api run has done so far. None yet is an empty list."""
    plan = await repository.plan_for_run(db, user_id=user_id, run_id=run_id)
    if plan is None:
        return {"steps": []}
    events = await request.app.state.event_log.read_after(service.stream_key(plan.id), 0)
    return {"steps": service.steps_from(events)}
