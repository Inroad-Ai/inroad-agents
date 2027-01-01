"""Admin views of agent runs, and starting the judge that scores them. Only a caller in
observability_callers (the admin deployment) may call them: reading needs the
observability:read scope, starting a run observability:evaluate."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from app.core.security.service_auth import ServiceScope, require_service_caller
from app.observability import evals, judging, service, threads
from app.observability.config import config
from app.observability.schemas import (
    CallDetail,
    EvalComparison,
    EvalRunDetail,
    EvalRunPage,
    EvalTrend,
    FailurePage,
    JudgeBatch,
    JudgeModels,
    JudgeModelsRequest,
    JudgeSetup,
    JudgeStart,
    JudgeStarted,
    PeoplePage,
    PersonGoals,
    RunPage,
    RunTree,
    ThreadDetail,
    ThreadList,
    Usage,
    UserUsage,
)

router = APIRouter(
    prefix="/v1/observability",
    tags=["observability"],
    dependencies=[
        Depends(
            require_service_caller(
                ServiceScope.OBSERVABILITY_READ, lambda: config.observability_callers
            )
        )
    ],
)

evaluate_router = APIRouter(
    prefix="/v1/observability",
    tags=["observability"],
    dependencies=[
        Depends(
            require_service_caller(
                ServiceScope.OBSERVABILITY_EVALUATE, lambda: config.observability_callers
            )
        )
    ],
)

StepStatus = Literal["running", "done", "failed", "skipped"]
CallStatus = Literal[
    "error", "rate_limited", "key_rejected", "invalid_output", "not_configured", "budget_exceeded"
]
GroupBy = Literal["journey", "model", "agent", "role", "day", "key_source", "kind"]

Limit = Query(default=50, ge=1, le=100)
Cursor = Query(default=None, max_length=200)
# Jobs and calls made by an eval run are left out of the other views unless asked for.
IncludeEvals = Query(default=False)


def _bad_cursor() -> HTTPException:
    return HTTPException(status_code=422, detail="Invalid cursor")


@router.get("/runs", response_model=RunPage)
async def list_runs(
    kind: str | None = Query(default=None, max_length=60),
    journey: str | None = Query(default=None, max_length=60),
    status: StepStatus | None = None,
    user_id: uuid.UUID | None = None,
    thread_id: str | None = Query(default=None, max_length=200),
    since: datetime | None = None,
    until: datetime | None = None,
    limit: int = Limit,
    cursor: str | None = Cursor,
    include_evals: bool = IncludeEvals,
) -> RunPage:
    try:
        return await service.runs(
            limit=limit,
            cursor=cursor,
            kind=kind,
            journey=journey,
            status=status,
            user_id=user_id,
            thread_id=thread_id,
            since=since,
            until=until,
            include_evals=include_evals,
        )
    except service.BadCursor as exc:
        raise _bad_cursor() from exc


@router.get("/runs/{job_id}", response_model=RunTree)
async def get_run(job_id: uuid.UUID) -> RunTree:
    tree = await service.run_tree(job_id)
    if tree is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return tree


@router.get("/calls/{call_id}", response_model=CallDetail)
async def get_call(call_id: uuid.UUID) -> CallDetail:
    found = await service.call(call_id)
    if found is None:
        raise HTTPException(status_code=404, detail="Call not found")
    return found


@router.get("/usage", response_model=Usage)
async def get_usage(
    group_by: GroupBy = "day",
    since: datetime | None = None,
    until: datetime | None = None,
    include_evals: bool = IncludeEvals,
) -> Usage:
    return await service.usage(
        group_by=group_by, since=since, until=until, include_evals=include_evals
    )


@router.get("/failures", response_model=FailurePage)
async def list_failures(
    status: CallStatus | None = None,
    provider: str | None = Query(default=None, max_length=40),
    since: datetime | None = None,
    until: datetime | None = None,
    limit: int = Limit,
    cursor: str | None = Cursor,
    include_evals: bool = IncludeEvals,
) -> FailurePage:
    try:
        return await service.failures(
            limit=limit,
            cursor=cursor,
            status=status,
            provider=provider,
            since=since,
            until=until,
            include_evals=include_evals,
        )
    except service.BadCursor as exc:
        raise _bad_cursor() from exc


@router.get("/users/{user_id}", response_model=UserUsage)
async def get_user(
    user_id: uuid.UUID,
    since: datetime | None = None,
    until: datetime | None = None,
    limit: int = Limit,
    cursor: str | None = Cursor,
) -> UserUsage:
    try:
        return await service.user_usage(
            user_id, since=since, until=until, limit=limit, cursor=cursor
        )
    except service.BadCursor as exc:
        raise _bad_cursor() from exc


@router.get("/people", response_model=PeoplePage)
async def list_people(
    # High, because names are not in the record: the admin API adds them and searches there.
    limit: int = Query(default=50, ge=1, le=5000),
    include_evals: bool = IncludeEvals,
) -> PeoplePage:
    return await threads.people(limit=limit, include_evals=include_evals)


@router.get("/users/{user_id}/goals", response_model=PersonGoals)
async def list_goals(user_id: uuid.UUID) -> PersonGoals:
    return await threads.goals(user_id)


@router.get("/threads", response_model=ThreadList)
async def list_threads(
    user_id: uuid.UUID,
    goal_id: uuid.UUID | None = None,
    no_goal: bool = False,
) -> ThreadList:
    return await threads.threads(user_id, goal_id=goal_id, no_goal=no_goal)


@router.get("/threads/{thread_id}", response_model=ThreadDetail)
async def get_thread(
    thread_id: str,
    user_id: uuid.UUID,
) -> ThreadDetail:
    if len(thread_id) > 200:
        raise HTTPException(status_code=422, detail="Invalid thread")
    found = await threads.thread_detail(user_id, thread_id)
    if found is None:
        raise HTTPException(status_code=404, detail="Thread not found")
    return found


@router.get("/evals/runs", response_model=EvalRunPage)
async def list_eval_runs(
    kind: str | None = Query(default=None, max_length=60),
    limit: int = Limit,
    cursor: str | None = Cursor,
) -> EvalRunPage:
    try:
        return await evals.runs(kind=kind, limit=limit, cursor=cursor)
    except service.BadCursor as exc:
        raise _bad_cursor() from exc


@router.get("/evals/runs/{run_id}", response_model=EvalRunDetail)
async def get_eval_run(run_id: uuid.UUID) -> EvalRunDetail:
    found = await evals.run_detail(run_id)
    if found is None:
        raise HTTPException(status_code=404, detail="Eval run not found")
    return found


@router.get("/evals/compare", response_model=EvalComparison)
async def compare_eval_runs(base: uuid.UUID, target: uuid.UUID) -> EvalComparison:
    found = await evals.compare(base, target)
    if found is None:
        raise HTTPException(status_code=404, detail="Eval run not found")
    return found


@router.get("/evals/trend", response_model=EvalTrend)
async def eval_trend(
    kind: str | None = Query(default=None, max_length=60),
    days: int = Query(default=90, ge=1, le=365),
) -> EvalTrend:
    return await evals.trend(kind=kind, days=days)


@router.get("/evals/judge", response_model=JudgeSetup)
async def judge_setup(request: Request) -> JudgeSetup:
    return await judging.setup(request.app.state.redis)


@router.get("/evals/judge/batches/{batch_id}", response_model=JudgeBatch)
async def judge_batch(batch_id: uuid.UUID, request: Request) -> JudgeBatch:
    found = await judging.read(request.app.state.redis, batch_id)
    if found is None:
        raise HTTPException(status_code=404, detail="Evaluation not found")
    return found


@evaluate_router.post("/evals/judge/models", response_model=JudgeModels)
async def judge_models(body: JudgeModelsRequest) -> JudgeModels:
    return JudgeModels(models=await judging.models(body))


@evaluate_router.post("/evals/judge", response_model=JudgeStarted, status_code=202)
async def start_judge(body: JudgeStart, request: Request) -> JudgeStarted:
    return JudgeStarted(batch_id=await judging.start(request.app.state.redis, body))
