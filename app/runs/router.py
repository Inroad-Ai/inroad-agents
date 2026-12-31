from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.core.security.dependencies import caller_for
from app.core.security.service_auth import ServiceScope
from app.memory import repository as memory_repository
from app.runs import repository, service
from app.runs.schemas import PlanCreate, PlanCreated
from app.streaming.sse import sse_response, sse_stream

router = APIRouter(prefix="/v1/plans", tags=["plans"])
goal_router = APIRouter(prefix="/v1/goals", tags=["plans"])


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
        request=body.request,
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


@goal_router.get("/{goal_id}/plan", dependencies=[Depends(caller_for(ServiceScope.PLANS_READ))])
async def goal_plan(
    goal_id: uuid.UUID,
    request: Request,
    user_id: uuid.UUID = Query(...),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Where the goal's newest plan stands, what its missions have done and what its
    research found."""
    plan = await repository.latest_plan_for_goal(db, user_id=user_id, goal_id=goal_id)
    if plan is None:
        return {"status": "none", "steps": [], "summary": "", "findings": []}
    events = await request.app.state.event_log.read_after(service.stream_key(plan.id), 0)
    ended = [e for e in events if e.type == "plan.finished"]
    return {
        "status": plan.status,
        "steps": service.steps_from(events),
        "summary": ended[-1].summary if ended else "",
        "findings": await service.findings(
            db,
            user_id=user_id,
            goal_id=goal_id,
            so_far=service.found_so_far(plan.status, events),
        ),
    }


@goal_router.get(
    "/{goal_id}/suggestions", dependencies=[Depends(caller_for(ServiceScope.PLANS_READ))]
)
async def goal_suggestions(
    goal_id: uuid.UUID, user_id: uuid.UUID = Query(...), db: AsyncSession = Depends(get_db)
) -> dict[str, list[dict[str, Any]]]:
    """The next steps the goal's newest run suggested, each an objective to press."""
    found = await memory_repository.latest_suggestions(db, user_id=user_id, goal_id=goal_id)
    return {"suggestions": found}
