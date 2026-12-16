from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.core.deps import build_tools
from app.core.security.dependencies import caller_for
from app.core.security.service_auth import ServiceScope
from app.planner.planner import make_plan
from app.projects import repository, service
from app.projects.schemas import (
    Preview,
    ProjectAction,
    ProjectCreate,
    ProjectList,
    ProjectOut,
    steps_for,
)

router = APIRouter(prefix="/v1/projects", tags=["projects"])
_write = [Depends(caller_for(ServiceScope.PLANS_WRITE))]
_read = [Depends(caller_for(ServiceScope.PLANS_READ))]
_NOT_FOUND = HTTPException(status_code=404, detail="Project not found")


async def _goal(body: ProjectCreate) -> tuple[dict[str, Any], dict[str, Any]]:
    """The person's goal and profile, read through inroad-api with their capability."""
    tools = build_tools(body.capability)
    try:
        context = await tools.api.context(body.user_id)
    finally:
        await tools.aclose()
    goal = next((g for g in context.get("goals", []) if str(g["id"]) == str(body.goal_id)), None)
    if goal is None:
        raise HTTPException(status_code=404, detail="Goal not found")
    return goal, context.get("profile") or {}


@router.post("/preview", response_model=Preview, dependencies=_write)
async def preview(body: ProjectCreate) -> Preview:
    goal, profile = await _goal(body)
    tools = build_tools(body.capability)
    try:
        plan, planned_by = await make_plan(
            body.user_id, goal, profile, tools.keys, request=body.request
        )
    finally:
        await tools.aclose()
    return Preview(
        name=service.name_for(body.request),
        steps=steps_for(),
        search=[{"agent": m.agent, "brief": m.brief} for m in plan.missions],
        planned_by=planned_by,
    )


@router.post(
    "", response_model=ProjectOut, status_code=status.HTTP_202_ACCEPTED, dependencies=_write
)
async def create(
    body: ProjectCreate, request: Request, db: AsyncSession = Depends(get_db)
) -> ProjectOut:
    goal, _ = await _goal(body)
    state = request.app.state
    project = await service.create(
        db,
        state.arq,
        state.redis,
        user_id=body.user_id,
        goal=goal,
        request=body.request,
        capability=body.capability,
    )
    return ProjectOut.of(project)


@router.get("", response_model=ProjectList, dependencies=_read)
async def list_projects(
    user_id: uuid.UUID = Query(...), db: AsyncSession = Depends(get_db)
) -> ProjectList:
    rows = await repository.list_for_user(db, user_id=user_id)
    return ProjectList(items=[ProjectOut.of(p) for p in rows])


@router.get("/{project_id}", response_model=ProjectOut, dependencies=_read)
async def open_project(
    project_id: uuid.UUID, user_id: uuid.UUID = Query(...), db: AsyncSession = Depends(get_db)
) -> ProjectOut:
    project = await repository.get(db, user_id=user_id, project_id=project_id)
    if project is None:
        raise _NOT_FOUND
    return ProjectOut.of(project)


@router.post("/{project_id}/pause", response_model=ProjectOut, dependencies=_write)
async def pause(
    project_id: uuid.UUID, body: ProjectAction, db: AsyncSession = Depends(get_db)
) -> ProjectOut:
    project = await service.pause(db, user_id=body.user_id, project_id=project_id)
    if project is None:
        raise _NOT_FOUND
    return ProjectOut.of(project)


@router.post("/{project_id}/resume", response_model=ProjectOut, dependencies=_write)
async def resume(
    project_id: uuid.UUID, body: ProjectAction, request: Request, db: AsyncSession = Depends(get_db)
) -> ProjectOut:
    state = request.app.state
    project = await service.resume(
        db,
        state.arq,
        state.redis,
        user_id=body.user_id,
        project_id=project_id,
        capability=body.capability,
    )
    if project is None:
        raise _NOT_FOUND
    return ProjectOut.of(project)


@router.post("/{project_id}/approve", response_model=ProjectOut, dependencies=_write)
async def approve(
    project_id: uuid.UUID, body: ProjectAction, db: AsyncSession = Depends(get_db)
) -> ProjectOut:
    project = await service.approve(db, user_id=body.user_id, project_id=project_id)
    if project is None:
        if await repository.get(db, user_id=body.user_id, project_id=project_id) is None:
            raise _NOT_FOUND
        raise HTTPException(status_code=409, detail="Nothing to approve yet")
    return ProjectOut.of(project)
