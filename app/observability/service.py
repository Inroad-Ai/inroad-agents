"""Builds the admin views from the record in LangSmith: run lists with totals per
model, one run as a tree, one model call in full, usage and failures."""

from __future__ import annotations

import asyncio
import base64
import uuid
from collections import defaultdict
from datetime import datetime
from decimal import Decimal
from typing import Any

from app.observability import content, redact, repository
from app.observability.repository import Row
from app.observability.schemas import (
    CallDetail,
    CallSummary,
    FailedCall,
    FailurePage,
    ModelTotals,
    RunPage,
    RunSummary,
    RunTree,
    StepNode,
    Usage,
    UsageRow,
    UserUsage,
)


class BadCursor(ValueError):
    pass


def encode_cursor(at: datetime, row_id: uuid.UUID) -> str:
    return base64.urlsafe_b64encode(f"{at.isoformat()}|{row_id}".encode()).decode()


def decode_cursor(cursor: str | None) -> tuple[datetime, uuid.UUID] | None:
    if not cursor:
        return None
    try:
        at, row_id = base64.urlsafe_b64decode(cursor.encode()).decode().split("|")
        return datetime.fromisoformat(at), uuid.UUID(row_id)
    except (ValueError, UnicodeDecodeError) as exc:
        raise BadCursor("bad cursor") from exc


def _sum_cost(values: list[Decimal | None]) -> Decimal | None:
    known = [v for v in values if v is not None]
    return sum(known, Decimal(0)) if known else None


async def _summaries(jobs: list[Row]) -> list[RunSummary]:
    ids = [j.id for j in jobs]
    per_model: dict[uuid.UUID, list[ModelTotals]] = defaultdict(list)
    totals, failed = await asyncio.gather(
        repository.call_totals(ids), repository.failed_children(ids)
    )
    for row in totals:
        per_model[row.job_id].append(
            ModelTotals(
                provider=row.provider,
                model=row.model,
                calls=row.calls,
                failed_calls=row.failed_calls,
                input_tokens=row.input_tokens,
                output_tokens=row.output_tokens,
                cost_usd=row.cost_usd,
            )
        )
    out = []
    for j in jobs:
        models = per_model.get(j.id, [])
        out.append(
            RunSummary(
                id=j.id,
                kind=j.name,
                status=j.status,
                error=j.error,
                journey=j.journey,
                thread_kind=j.thread_kind,
                thread_id=j.thread_id,
                plan_id=j.plan_id,
                turn_id=j.turn_id,
                user_id=j.user_id,
                user_name=j.user_name,
                user_email=j.user_email,
                started_at=j.started_at,
                ended_at=j.ended_at,
                latency_ms=j.latency_ms,
                calls=sum(m.calls for m in models),
                failed_calls=sum(m.failed_calls for m in models),
                input_tokens=sum(m.input_tokens for m in models),
                output_tokens=sum(m.output_tokens for m in models),
                cost_usd=_sum_cost([m.cost_usd for m in models]),
                models=models,
                failed_children=failed.get(j.id, 0),
            )
        )
    return out


async def runs(*, limit: int, cursor: str | None, **filters: Any) -> RunPage:
    jobs = await repository.list_jobs(cursor=decode_cursor(cursor), limit=limit, **filters)
    last = jobs[-1] if len(jobs) == limit else None
    return RunPage(
        items=await _summaries(jobs),
        next_cursor=encode_cursor(last.started_at, last.id) if last else None,
    )


async def run_tree(job_id: uuid.UUID) -> RunTree | None:
    job = await repository.get_job(job_id)
    if job is None:
        return None
    calls_by_step: dict[uuid.UUID | None, list[CallSummary]] = defaultdict(list)
    (summary,), calls, steps = await asyncio.gather(
        _summaries([job]), repository.job_calls(job_id), repository.job_steps(job_id)
    )
    for row in calls:
        call = CallSummary.model_validate(row, from_attributes=True)
        calls_by_step[call.step_id].append(call)
    nodes: dict[uuid.UUID, StepNode] = {}
    for s in steps:
        nodes[s.id] = StepNode(
            id=s.id,
            parent_id=s.parent_id,
            kind=s.kind,
            name=s.name,
            status=s.status,
            error=s.error,
            mission_id=s.mission_id,
            approval_id=s.approval_id,
            started_at=s.started_at,
            ended_at=s.ended_at,
            latency_ms=s.latency_ms,
            input=s.input,
            output=s.output,
            meta=s.meta,
            **redact.described(s.kind, s.name, s.output),
            calls=calls_by_step.get(s.id, []),
            children=[],
        )
    top: list[StepNode] = []
    for s in steps:
        parent = nodes.get(s.parent_id) if s.parent_id else None
        (parent.children if parent else top).append(nodes[s.id])
    # Calls made at the job level, or under a step that was not saved.
    loose = [c for key, made in calls_by_step.items() if key not in nodes for c in made]
    asked, answered = job.input, job.output
    if _is_empty(asked) or _is_empty(answered):
        edges = await repository.first_input_and_recent_outputs(job_id)
        if edges is not None:
            first_input, outputs = edges
            if _is_empty(asked):
                message = content.asked_text(job.name, first_input)
                asked = {"message": message} if message else asked
            if _is_empty(answered):
                answer = next((t for t in map(content.answer_text, outputs) if t), "")
                answered = {"answer": answer} if answer else answered
    return RunTree(run=summary, input=asked, output=answered, calls=loose, steps=top)


def _is_empty(value: Any) -> bool:
    return value is None or value == "" or value == {} or value == []


async def call(call_id: uuid.UUID) -> CallDetail | None:
    row = await repository.get_call(call_id)
    return CallDetail.model_validate(row, from_attributes=True) if row else None


async def failures(*, limit: int, cursor: str | None, **filters: Any) -> FailurePage:
    rows = await repository.list_failures(cursor=decode_cursor(cursor), limit=limit, **filters)
    last = rows[-1] if len(rows) == limit else None
    return FailurePage(
        items=[FailedCall.model_validate(r, from_attributes=True) for r in rows],
        next_cursor=encode_cursor(last.created_at, last.id) if last else None,
    )


def _usage_rows(rows: list[Any]) -> list[UsageRow]:
    return [
        UsageRow(
            key=None if r.key is None else str(r.key),
            calls=r.calls,
            failed_calls=r.failed_calls,
            input_tokens=r.input_tokens,
            output_tokens=r.output_tokens,
            cost_usd=r.cost_usd,
            avg_latency_ms=_ms(getattr(r, "avg_latency_ms", None)),
            slowest_latency_ms=_ms(getattr(r, "slowest_latency_ms", None)),
        )
        for r in rows
    ]


def _ms(value: Any) -> int | None:
    return None if value is None else round(float(value))


async def usage(*, group_by: str, **filters: Any) -> Usage:
    rows = await repository.usage(group_by=group_by, user_id=None, **filters)
    return Usage(group_by=group_by, rows=_usage_rows(rows))


async def user_usage(
    user_id: uuid.UUID,
    *,
    since: datetime | None,
    until: datetime | None,
    limit: int,
    cursor: str | None,
) -> UserUsage:
    totals = repository.usage(group_by="model", user_id=user_id, since=since, until=until)
    page = runs(
        limit=limit,
        cursor=cursor,
        kind=None,
        journey=None,
        status=None,
        user_id=user_id,
        thread_id=None,
        since=since,
        until=until,
    )
    rows, found = await asyncio.gather(totals, page)
    return UserUsage(
        user_id=user_id,
        user_name=None,
        user_email=None,
        totals=_usage_rows(rows),
        runs=found,
    )
