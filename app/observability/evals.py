"""Admin views of eval runs (evals/ writes them through evals/record.py): a
list of runs, one run with its cases, two runs compared case by case, and the
pass rate over time."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from app.observability import repository
from app.observability.repository import Row
from app.observability.schemas import (
    EvalCase,
    EvalCaseChange,
    EvalComparison,
    EvalRunDetail,
    EvalRunPage,
    EvalRunSummary,
    EvalTrend,
    EvalTrendPoint,
)
from app.observability.service import decode_cursor, encode_cursor

# A case that passes in both runs (or fails in both) counts as better or worse
# only when its score moved by at least this much, on the 0 to 100 scale.
SCORE_STEP = Decimal(5)
CHANGE_ORDER = ("worse", "better", "new", "missing", "same")


def _rate(passed: int, cases: int) -> float | None:
    return round(passed / cases, 4) if cases else None


def summary(run: Row) -> EvalRunSummary:
    meta = run.meta if isinstance(run.meta, dict) else {}
    tokens = meta.get("tokens")
    return EvalRunSummary(
        id=run.id,
        kind=run.kind,
        label=run.label,
        provider=run.provider,
        model=run.model,
        status=run.status,
        started_at=run.started_at,
        ended_at=run.ended_at,
        cases=run.cases,
        passed=run.passed,
        failed=run.failed,
        pass_rate=_rate(run.passed, run.cases),
        avg_latency_ms=run.avg_latency_ms,
        slowest_latency_ms=run.slowest_latency_ms,
        judge_provider=meta.get("judge_provider"),
        judge_model=meta.get("judge_model"),
        not_scored=meta.get("not_scored") or 0,
        judge_tokens=sum(tokens.values()) if isinstance(tokens, dict) and tokens else None,
        batch_id=meta.get("batch_id"),
    )


def _case(row: Row) -> EvalCase:
    job_ids = [j for j in row.job_ids or [] if isinstance(j, str)]
    try:
        job_id = uuid.UUID(job_ids[0]) if job_ids else None
    except ValueError:
        job_id = None
    return EvalCase(
        case=row.case,
        passed=row.passed,
        score=row.score,
        reason=row.reason,
        latency_ms=row.latency_ms,
        expected=row.expected,
        got=row.got,
        user_id=row.user_id,
        thread_id=row.thread_id,
        job_id=job_id,
    )


async def runs(*, kind: str | None, limit: int, cursor: str | None) -> EvalRunPage:
    found = await repository.list_eval_runs(kind=kind, cursor=decode_cursor(cursor), limit=limit)
    last = found[-1] if len(found) == limit else None
    return EvalRunPage(
        items=[summary(r) for r in found],
        next_cursor=encode_cursor(last.started_at, last.id) if last else None,
        kinds=await repository.eval_kinds(),
    )


async def run_detail(run_id: uuid.UUID) -> EvalRunDetail | None:
    run = await repository.get_eval_run(run_id)
    if run is None:
        return None
    rows = await repository.eval_results(run_id)
    return EvalRunDetail(run=summary(run), cases=[_case(r) for r in rows])


def change(base: EvalCase | None, target: EvalCase | None) -> str:
    if base is None:
        return "new"
    if target is None:
        return "missing"
    if base.passed != target.passed:
        return "better" if target.passed else "worse"
    if base.score is not None and target.score is not None:
        moved = target.score - base.score
        if moved >= SCORE_STEP:
            return "better"
        if moved <= -SCORE_STEP:
            return "worse"
    return "same"


async def compare(base_id: uuid.UUID, target_id: uuid.UUID) -> EvalComparison | None:
    base_run = await repository.get_eval_run(base_id)
    target_run = await repository.get_eval_run(target_id)
    if base_run is None or target_run is None:
        return None
    base = {r.case: _case(r) for r in await repository.eval_results(base_id)}
    target = {r.case: _case(r) for r in await repository.eval_results(target_id)}
    changes = [
        EvalCaseChange(
            case=name,
            change=change(base.get(name), target.get(name)),
            base=base.get(name),
            target=target.get(name),
        )
        for name in sorted(base.keys() | target.keys())
    ]
    changes.sort(key=lambda c: CHANGE_ORDER.index(c.change))
    count = {name: sum(c.change == name for c in changes) for name in CHANGE_ORDER}
    return EvalComparison(
        base=summary(base_run),
        target=summary(target_run),
        worse=count["worse"],
        better=count["better"],
        same=count["same"],
        new=count["new"],
        missing=count["missing"],
        cases=changes,
    )


async def trend(*, kind: str | None, days: int, limit: int = 200) -> EvalTrend:
    since = datetime.now(UTC) - timedelta(days=days)
    found = await repository.eval_trend(kind=kind, since=since, limit=limit)
    return EvalTrend(
        points=[
            EvalTrendPoint(
                id=r.id,
                kind=r.kind,
                model=r.model,
                started_at=r.started_at,
                cases=r.cases,
                passed=r.passed,
                pass_rate=_rate(r.passed, r.cases),
                avg_latency_ms=r.avg_latency_ms,
            )
            for r in found
        ]
    )
