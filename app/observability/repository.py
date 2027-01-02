"""Reads the agents' record back from LangSmith, the only place it is kept, as the rows
that were written (langsmith_write.py). Nothing is saved or cached here.

Every read returns the whole answer or raises RecordUnavailable: a page that failed
halfway must never look like a person with less history. These are admin views across
people, served only to a caller holding the observability:read scope."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections import defaultdict
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from functools import partial
from types import SimpleNamespace
from typing import Any
from weakref import WeakKeyDictionary

import httpx
from langchain_core.messages import convert_to_messages, messages_to_dict
from langsmith._exceptions import LangsmithError
from langsmith.utils import LangSmithError, LangSmithNotFoundError

from app.core.errors import AppError
from app.core.logging import exception_fields
from app.observability.config import config
from app.observability.langsmith_write import LS_PROVIDERS, active, client

logger = logging.getLogger(__name__)

Row = SimpleNamespace
Cursor = tuple[datetime, uuid.UUID]

# LangSmith looks back one day unless told otherwise, and keeps nothing longer than this.
LONGEST_KEPT = timedelta(days=180)
# A step still open after this long lost its worker.
STUCK_AFTER = timedelta(minutes=30)
# Whole-history reads are split here and read side by side.
_SLICES = tuple(timedelta(days=d) for d in (1, 3, 7, 14, 30))
# LangSmith now and then leaves a request hanging, so one is given up early and asked again
# (the client tries three times), inside a limit for the whole read.
REQUEST_SECONDS = 7.0
READ_SECONDS = 25.0
# Reads sent at one moment by this process. Waiting for a turn is not counted as slowness.
READS_AT_ONCE = 12
IDS_PER_QUERY = 50
AT_ONCE = 8

_LIGHT = ["ID", "START_TIME", "END_TIME", "ERROR", "METADATA", "PARENT_RUN_IDS", "TRACE_ID"]
_FULL = [*_LIGHT, "INPUTS", "OUTPUTS", "EXTRA"]
_PROVIDERS = {theirs: ours for ours, theirs in LS_PROVIDERS.items()}


class RecordUnavailable(AppError):
    """504 when LangSmith did not answer, so the admin side can tell it from this service
    being down; 503 when the record is switched off."""

    def __init__(self, code: str = "agent_record_unavailable", status_code: int = 504) -> None:
        super().__init__(
            code, "The agent record in LangSmith cannot be read right now", status_code=status_code
        )


# --- asking LangSmith ---------------------------------------------------------------


@dataclass(frozen=True)
class Query:
    """A search by our own labels, as LangSmith reads it and as the same test in Python."""

    text: str
    holds: Callable[[dict[str, Any]], bool]


def _is(key: str, value: str) -> Query:
    """Runs whose metadata has exactly this value. JSON quoting keeps an admin's search
    text a value, whatever it holds."""
    return Query(
        f"and(eq(metadata_key,{json.dumps(key)}),eq(metadata_value,{json.dumps(value)}))",
        lambda found: found.get(key) is not None and str(found[key]) == value,
    )


def _all(*parts: Query | None) -> Query:
    found = [p for p in parts if p]
    if len(found) == 1:
        return found[0]
    text = ",".join(p.text for p in found)
    return Query(f"and({text})", lambda labels: all(p.holds(labels) for p in found))


def _any(parts: Iterable[Query]) -> Query:
    found = list(parts)
    if len(found) == 1:
        return found[0]
    text = ",".join(p.text for p in found)
    return Query(f"or({text})", lambda labels: any(p.holds(labels) for p in found))


def _not(part: Query) -> Query:
    return Query(f"not({part.text})", lambda labels: not part.holds(labels))


def _among(key: str, values: Iterable[Any]) -> Query:
    return _any(_is(key, str(v)) for v in values)


def _with_open(query: Query) -> str:
    """LangSmith finds a run by its labels only a few seconds after it has ended. Work that is
    running, or whose worker died, would be missing, so all of it is asked for as well and
    its labels are checked here."""
    return f'or({query.text},eq(status,"pending"))'


_project_ids: dict[str, str] = {}
_initialization_locks: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = (
    WeakKeyDictionary()
)


def _initialization_turn() -> asyncio.Lock:
    return _initialization_locks.setdefault(asyncio.get_running_loop(), asyncio.Lock())


async def _project_id(name: str) -> str | None:
    """None while the project does not exist: LangSmith makes it with the first run."""
    if name not in _project_ids:
        # Whole-history slices start together. Share their cold lookup instead of
        # asking LangSmith for the same project once for every slice.
        async with _initialization_turn():
            if name not in _project_ids:
                try:
                    found = await asyncio.to_thread(client().read_project, project_name=name)
                except LangSmithNotFoundError:
                    return None
                _project_ids[name] = str(found.id)
    return _project_ids[name]


async def _runs(
    query: Query,
    *,
    project: str | None = None,
    full: bool = False,
    since: datetime | None = None,
    until: datetime | None = None,
    **only: Any,
) -> AsyncIterator[Any]:
    """Matching runs, newest first, through every page. `until` is not included."""
    project_id = await _project_id(project or config.langsmith_project)
    if project_id is None:
        return
    oldest = datetime.now(UTC) - LONGEST_KEPT
    since = max(_utc(since), oldest) if since else oldest
    if until is not None:
        until = _utc(until)
        if until <= since:
            return
        only["max_start_time"] = until
    seen: set[str] = set()
    # Its first use asks LangSmith for its version and creates its async client.
    # Initialize once at a time, away from the event loop.
    async with _initialization_turn():
        runs = await asyncio.to_thread(lambda: client().runs)
    async for run in runs.query(
        project_ids=[project_id],
        filter=_with_open(query),
        min_start_time=since,
        page_size=100 if full else 1000,
        selects=_FULL if full else _LIGHT,  # type: ignore[arg-type]
        timeout=REQUEST_SECONDS,
        **only,
    ):
        # A run that lands while the pages are read can push another onto the next page.
        if str(run.id) not in seen and query.holds(run.metadata or {}):
            seen.add(str(run.id))
            yield run


def _utc(at: datetime) -> datetime:
    return at if at.tzinfo else at.replace(tzinfo=UTC)


_turns: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = WeakKeyDictionary()


def _turn() -> asyncio.Semaphore:
    return _turns.setdefault(asyncio.get_running_loop(), asyncio.Semaphore(READS_AT_ONCE))


async def _guard[R](work: Callable[[], Awaitable[R]]) -> R:
    """One place where not being able to read becomes a clear answer."""
    if not active():
        raise RecordUnavailable("agent_record_off", status_code=503)
    try:
        async with _turn(), asyncio.timeout(READ_SECONDS):
            return await work()
    except (LangsmithError, LangSmithError, httpx.HTTPError, TimeoutError, OSError) as exc:
        logger.warning("observability.read_failed", extra={"extra_fields": exception_fields(exc)})
        raise RecordUnavailable() from exc


async def _list(query: Query, make: Callable[[Any], Row], **options: Any) -> list[Row]:
    async def read() -> list[Row]:
        return [make(run) async for run in _runs(query, **options)]

    return await _guard(read)


async def _scan(
    query: Query,
    make: Callable[[Any], Row],
    *,
    since: datetime | None = None,
    until: datetime | None = None,
    **options: Any,
) -> list[Row]:
    """A whole-history read, newest first: one query per slice of time, side by side."""
    now = datetime.now(UTC)
    edges = [now - s for s in _SLICES]
    start = _utc(since) if since else None
    inner = [e for e in edges if (not start or e > start) and (not until or e < _utc(until))]
    slices = list(zip([*inner, since], [until, *inner], strict=True))
    parts = await asyncio.gather(
        *(_list(query, make, since=low, until=high, **options) for low, high in slices)
    )
    return [row for part in parts for row in part]


async def _by_ids(
    key: str, ids: list[uuid.UUID], extra: Query | None, make: Callable[[Any], Row], **options: Any
) -> list[Row]:
    chunks = [ids[i : i + IDS_PER_QUERY] for i in range(0, len(ids), IDS_PER_QUERY)]
    parts = await asyncio.gather(
        *(_list(_all(_among(key, chunk), extra), make, **options) for chunk in chunks)
    )
    return [row for part in parts for row in part]


async def _page(
    query: Query,
    make: Callable[[Any], Row],
    at: str,
    *,
    keep: Callable[[Row], bool],
    cursor: Cursor | None,
    limit: int,
    until: datetime | None,
    **options: Any,
) -> list[Row]:
    """The newest `limit` rows after the cursor. Rows of one instant are ordered by id, so
    a page never repeats or skips one of them."""
    if cursor is not None:
        after = cursor[0] + timedelta(microseconds=1)
        until = min(_utc(until), after) if until else after

    async def read() -> list[Row]:
        rows: list[Row] = []
        async for run in _runs(query, until=until, **options):
            row = make(run)
            if len(rows) >= limit and getattr(row, at) != getattr(rows[-1], at):
                break
            if (cursor is None or (getattr(row, at), row.id) < cursor) and keep(row):
                rows.append(row)
        rows.sort(key=lambda r: (getattr(r, at), r.id), reverse=True)
        return rows[:limit]

    return await _guard(read)


# --- runs back into rows ------------------------------------------------------------


def _uuid(value: Any) -> uuid.UUID | None:
    try:
        return uuid.UUID(str(value)) if value else None
    except ValueError:
        return None


def _parent(run: Any) -> uuid.UUID | None:
    return _uuid(run.parent_run_ids[-1]) if run.parent_run_ids else None


def _common(run: Any) -> dict[str, Any]:
    m = run.metadata or {}
    return {
        "id": uuid.UUID(str(run.id)),
        "job_id": _uuid(m.get("job_id")),
        "user_id": _uuid(m.get("user_id")),
        # Kept out of LangSmith; the admin API adds them from the person's account.
        "user_name": None,
        "user_email": None,
        "person_hidden": bool(m.get("person_hidden")),
        "journey": m.get("journey"),
        "thread_kind": m.get("thread_kind"),
        "thread_id": m.get("thread_id"),
        "parent_thread_id": m.get("parent_thread_id"),
        "plan_id": _uuid(m.get("plan_id")),
        "turn_id": m.get("turn_id"),
        "mission_id": m.get("mission_id"),
        "latency_ms": m.get("latency_ms"),
    }


def _side(value: Any, key: str, plain: str | None) -> Any:
    """What was recorded: a text or list was sent as {"input": …} or {"output": …}."""
    if not value:
        return None
    # Runs sent before `plain` was: only ours have that one key.
    wrapped = key in plain.split(",") if plain is not None else list(value) == [key]
    return value.get(key) if wrapped else value


def step_row(run: Any) -> Row:
    m = run.metadata or {}
    status, error, ended = m.get("status") or "running", run.error, run.end_time
    if status == "running" and run.start_time < datetime.now(UTC) - STUCK_AFTER:
        status, error = "failed", "abandoned"
    row = Row(
        **_common(run),
        parent_id=_parent(run),
        kind=m.get("kind"),
        name=m.get("step") or "",
        status=status,
        error=error,
        goal_id=_uuid(m.get("goal_id")),
        goal_title=m.get("goal_title"),
        approval_id=m.get("approval_id"),
        started_at=run.start_time,
        ended_at=ended if status != "running" else None,
        input=_side(run.inputs, "input", m.get("plain")),
        output=_side(run.outputs, "output", m.get("plain")),
        meta=m.get("meta"),
    )
    if row.latency_ms is None and row.ended_at:
        row.latency_ms = round((row.ended_at - row.started_at).total_seconds() * 1000)
    return row


def call_row(run: Any) -> Row:
    m = run.metadata or {}
    usage = m.get("usage_metadata") or {}
    provider = m.get("provider") or _PROVIDERS.get(str(m.get("ls_provider")), m.get("ls_provider"))
    return Row(
        **_common(run),
        created_at=run.start_time,
        step_id=_parent(run),
        job_kind=m.get("job_kind"),
        agent=m.get("agent"),
        role=m.get("role"),
        provider=provider,
        model=m.get("ls_model_name"),
        key_source=m.get("key_source"),
        prompt_name=m.get("prompt_name"),
        prompt_version=m.get("prompt_version"),
        input_tokens=m.get("input_tokens", usage.get("input_tokens")),
        output_tokens=m.get("output_tokens", usage.get("output_tokens")),
        cached_tokens=m.get(
            "cached_tokens", (usage.get("input_token_details") or {}).get("cache_read")
        ),
        reasoning_tokens=m.get(
            "reasoning_tokens", (usage.get("output_token_details") or {}).get("reasoning")
        ),
        tokens_estimated=bool(m.get("tokens_estimated")),
        cost_usd=_money(m.get("cost_usd", usage.get("total_cost"))),
        ttft_ms=m.get("ttft_ms"),
        status=m.get("status") or "error",
        error_class=m.get("error_class"),
        input=_saved_messages((run.inputs or {}).get("messages")),
        output=_saved_answer(run.outputs, m),
        tools=((run.extra or {}).get("invocation_params") or {}).get("tools"),
    )


def _money(value: Any) -> Decimal | None:
    try:
        return None if value is None else Decimal(str(value))
    except InvalidOperation:
        return None


def _saved_messages(messages: Any) -> Any:
    """Messages as they were recorded. Ones LangSmith got as recorded need no change."""
    if not messages:
        return None
    if any(isinstance(m, dict) and "data" in m for m in messages):
        return messages
    return messages_to_dict(convert_to_messages(messages))


def _saved_answer(outputs: Any, metadata: dict[str, Any]) -> Any:
    if not outputs:
        return None
    if "role" not in outputs and "data" not in outputs:
        return outputs
    (answer,) = _saved_messages([outputs])
    answer["data"] |= metadata.get("answer") or {}
    return answer


# --- jobs ---------------------------------------------------------------------------

_JOB, _CALL = _is("kind", "job"), _is("kind", "model_call")


async def list_jobs(
    *,
    kind: str | None,
    journey: str | None,
    status: str | None,
    user_id: uuid.UUID | None,
    thread_id: str | None,
    since: datetime | None,
    until: datetime | None,
    cursor: Cursor | None,
    limit: int,
    include_evals: bool = False,
    full: bool = False,
) -> list[Row]:
    marks = await _eval_marks() if not include_evals and not user_id else _NO_MARKS
    query = _all(
        _JOB,
        _is("step", kind) if kind else None,
        _is("journey", journey) if journey else None,
        _is("user_id", str(user_id)) if user_id else None,
        _is("thread_id", thread_id) if thread_id else None,
    )

    # The status is checked on the row: an abandoned job is still "running" in LangSmith.
    def keep(row: Row) -> bool:
        return (not status or row.status == status) and not _is_eval(row, marks)

    return await _page(
        query, step_row, "started_at", keep=keep, cursor=cursor, limit=limit, since=since,
        until=until, is_root=True, full=full,
    )  # fmt: skip


async def call_totals(job_ids: list[uuid.UUID]) -> list[Row]:
    """Per job and model: calls, failed calls, tokens and cost."""
    groups: dict[tuple[Any, ...], list[Row]] = defaultdict(list)
    for call in await _by_ids("job_id", job_ids, _CALL, call_row):
        groups[(call.job_id, call.provider, call.model)].append(call)
    return [
        Row(job_id=job_id, provider=provider, model=model, **_totals(calls))
        for (job_id, provider, model), calls in groups.items()
    ]


def _totals(calls: list[Row]) -> dict[str, Any]:
    costs = [c.cost_usd for c in calls if c.cost_usd is not None]
    return {
        "calls": len(calls),
        "failed_calls": sum(c.status != "ok" for c in calls),
        "input_tokens": sum(c.input_tokens or 0 for c in calls),
        "output_tokens": sum(c.output_tokens or 0 for c in calls),
        "cost_usd": sum(costs, Decimal(0)) if costs else None,
    }


async def failed_children(job_ids: list[uuid.UUID]) -> dict[uuid.UUID, int]:
    maybe = _among("status", ("failed", "running"))
    found: dict[uuid.UUID, int] = defaultdict(int)
    for row in await _by_ids("job_id", job_ids, maybe, step_row):
        if row.kind not in ("job", "model_call") and row.status == "failed" and row.job_id:
            found[row.job_id] += 1
    return dict(found)


async def get_job(job_id: uuid.UUID) -> Row | None:
    found = await _list(_JOB, step_row, ids=[str(job_id)], full=True)
    return found[0] if found else None


async def job_steps(job_id: uuid.UUID) -> list[Row]:
    kinds = _among("kind", ("agent", "tool", "data_call", "approval"))
    return _oldest_first(await _list(kinds, step_row, trace_id=str(job_id), full=True))


def _oldest_first(rows: list[Row], at: str = "started_at") -> list[Row]:
    return sorted(rows, key=lambda r: (getattr(r, at), r.id))


async def job_calls(job_id: uuid.UUID) -> list[Row]:
    """The job's model calls without their full text, which get_call serves."""
    return _oldest_first(await _list(_CALL, call_row, trace_id=str(job_id)), "created_at")


async def full_calls(job_id: uuid.UUID) -> list[Row]:
    found = await _list(_CALL, call_row, trace_id=str(job_id), full=True)
    return _oldest_first(found, "created_at")


async def first_input_and_recent_outputs(
    job_id: uuid.UUID, recent: int = 20
) -> tuple[Any, list[Any]] | None:
    """The input of the job's first model call and the outputs of its most
    recent calls, newest first (a blocked or failed call may have none)."""
    calls = await full_calls(job_id)
    return (calls[0].input, [c.output for c in calls[::-1][:recent]]) if calls else None


async def edges_of_jobs(job_ids: list[uuid.UUID]) -> dict[uuid.UUID, tuple[Any, list[Any]] | None]:
    gate = asyncio.Semaphore(AT_ONCE)

    async def one(job_id: uuid.UUID) -> tuple[Any, list[Any]] | None:
        async with gate:
            return await first_input_and_recent_outputs(job_id)

    return dict(zip(job_ids, await asyncio.gather(*map(one, job_ids)), strict=True))


async def get_call(call_id: uuid.UUID) -> Row | None:
    found = await _list(_CALL, call_row, ids=[str(call_id)], full=True)
    return found[0] if found else None


async def list_failures(
    *,
    status: str | None,
    provider: str | None,
    since: datetime | None,
    until: datetime | None,
    cursor: Cursor | None,
    limit: int,
    include_evals: bool = False,
) -> list[Row]:
    marks = _NO_MARKS if include_evals else await _eval_marks()
    query = _all(_CALL, _is("status", status) if status else _not(_is("status", "ok")))

    def keep(row: Row) -> bool:
        return (not provider or row.provider == provider) and not _is_eval(row, marks)

    return await _page(
        query, call_row, "created_at", keep=keep, cursor=cursor, limit=limit, since=since,
        until=until,
    )  # fmt: skip


async def usage(
    *,
    group_by: str,
    user_id: uuid.UUID | None,
    since: datetime | None,
    until: datetime | None,
    include_evals: bool = False,
) -> list[Row]:
    query = _all(_CALL, _is("user_id", str(user_id)) if user_id else None)
    calls, marks = await asyncio.gather(
        _scan(query, call_row, since=since, until=until),
        _eval_marks() if not user_id and not include_evals else _no_marks(),
    )
    groups: dict[str | None, list[Row]] = defaultdict(list)
    for call in calls:
        if not _is_eval(call, marks):
            groups[_usage_key(call, group_by)].append(call)
    out = []
    for key in sorted(groups, key=lambda k: (k is None, k or "")):
        took = [c.latency_ms for c in groups[key] if c.latency_ms is not None]
        out.append(
            Row(
                key=key,
                **_totals(groups[key]),
                avg_latency_ms=sum(took) / len(took) if took else None,
                slowest_latency_ms=max(took, default=None),
            )
        )
    return out


def _usage_key(call: Row, group_by: str) -> str | None:
    if group_by == "day":
        day = call.created_at.astimezone(UTC)
        return str(day.replace(hour=0, minute=0, second=0, microsecond=0))
    if group_by == "model":
        return f"{call.provider or ''}:{call.model or ''}"
    key: str | None = getattr(call, "job_kind" if group_by == "kind" else group_by)
    return key


# --- people and threads -------------------------------------------------------------


async def people(*, limit: int, include_evals: bool = False) -> list[Row]:
    """People with recorded jobs, most recently active first. People an eval
    created are left out unless asked for."""
    jobs, marks = await asyncio.gather(
        _scan(_JOB, step_row, is_root=True), _no_marks() if include_evals else _eval_marks()
    )
    grouped: dict[uuid.UUID, list[Row]] = defaultdict(list)
    for job in jobs:
        if job.user_id:
            grouped[job.user_id].append(job)
    found = [
        Row(
            user_id=user_id,
            runs=len(theirs),
            failed_runs=sum(j.status == "failed" for j in theirs),
            goals=len({j.goal_id for j in theirs if j.goal_id}),
            threads=len({j.thread_id or str(j.id) for j in theirs}),
            last_at=max(j.started_at for j in theirs),
        )
        for user_id, theirs in grouped.items()
        if not any(_is_eval(j, marks) for j in theirs)
    ]
    return sorted(found, key=lambda p: p.last_at, reverse=True)[:limit]


async def user_jobs(user_id: uuid.UUID, limit: int) -> list[Row]:
    """A person's newest jobs, newest first."""
    query = _all(_JOB, _is("user_id", str(user_id)))
    # Read light, then the text only of the jobs a thread title is made from.
    titled = _all(query, _among("step", ("chat_turn", "goal_run")))
    jobs, texts = await asyncio.gather(
        _scan(query, step_row, is_root=True),
        _scan(titled, step_row, is_root=True, full=True),
    )
    asked = {t.id: t.input for t in texts}
    for job in jobs:
        job.input = asked.get(job.id)
    return sorted(jobs, key=lambda j: (j.started_at, j.id), reverse=True)[:limit]


async def thread_jobs(user_id: uuid.UUID, thread_id: str, limit: int) -> list[Row]:
    """The newest jobs of one thread, oldest first. A job saved without a thread
    is its own thread, keyed "job:<id>"."""
    mine = _all(_JOB, _is("user_id", str(user_id)))
    if thread_id.startswith("job:"):
        job_id = _uuid(thread_id[4:])
        return await _list(mine, step_row, ids=[str(job_id)], full=True) if job_id else []
    newest = await _page(
        _all(mine, _is("thread_id", thread_id)), step_row, "started_at", keep=lambda row: True,
        cursor=None, limit=limit, until=None, is_root=True, full=True,
    )  # fmt: skip
    return newest[::-1]


async def agent_steps(job_ids: list[uuid.UUID]) -> list[Row]:
    """The agents and data calls of these jobs, and any other step that failed."""
    wanted = _any([_among("kind", ("agent", "data_call")), _among("status", ("failed", "running"))])
    rows = await _by_ids("job_id", job_ids, wanted, step_row, full=True)
    return _oldest_first(
        [
            r
            for r in rows
            if r.kind in ("agent", "data_call")
            or (r.kind in ("tool", "approval") and r.status == "failed")
        ]
    )


async def calls_of_jobs(job_ids: list[uuid.UUID]) -> list[Row]:
    return _oldest_first(await _by_ids("job_id", job_ids, _CALL, call_row), "created_at")


# --- evals (evals/record.py writes them) --------------------------------------------


def eval_run_row(run: Any) -> Row:
    m = run.metadata or {}
    return Row(
        id=uuid.UUID(str(run.id)),
        kind=m.get("eval_kind") or "",
        label=m.get("label"),
        provider=m.get("scored_provider"),
        model=m.get("scored_model"),
        status=m.get("status") or "done",
        started_at=run.start_time,
        ended_at=run.end_time,
        cases=m.get("cases") or 0,
        passed=m.get("passed") or 0,
        failed=m.get("failed") or 0,
        avg_latency_ms=m.get("avg_latency_ms"),
        slowest_latency_ms=m.get("slowest_latency_ms"),
        meta=m.get("meta"),
        made_users=m.get("made_users") or [],
        made_jobs=m.get("made_jobs") or [],
    )


def eval_case_row(run: Any) -> Row:
    m = run.metadata or {}
    outputs = run.outputs or {}
    return Row(
        case=m.get("case") or "",
        expected=(run.inputs or {}).get("expected"),
        got=outputs.get("got"),
        passed=bool(m.get("passed")),
        score=_money(m.get("score")),
        reason=outputs.get("reason"),
        latency_ms=m.get("latency_ms"),
        user_id=_uuid(m.get("user_id")),
        thread_id=m.get("thread_id"),
        job_ids=m.get("job_ids") or [],
    )


async def _eval_runs() -> list[Row]:
    project = config.langsmith_evals_project
    found = await _list(_is("kind", "eval_run"), eval_run_row, project=project)
    return sorted(found, key=lambda r: (r.started_at, r.id), reverse=True)


async def list_eval_runs(*, kind: str | None, cursor: Cursor | None, limit: int) -> list[Row]:
    return [
        r
        for r in await _eval_runs()
        if (not kind or r.kind == kind) and (cursor is None or (r.started_at, r.id) < cursor)
    ][:limit]


async def get_eval_run(run_id: uuid.UUID) -> Row | None:
    return next((r for r in await _eval_runs() if r.id == run_id), None)


async def eval_results(run_id: uuid.UUID) -> list[Row]:
    query = _all(_is("kind", "eval_case"), _is("eval_run_id", str(run_id)))
    project = config.langsmith_evals_project
    found = await _list(query, eval_case_row, project=project, full=True)
    return sorted(found, key=lambda c: (c.passed, c.case))


async def eval_trend(*, kind: str | None, since: datetime, limit: int) -> list[Row]:
    """Finished runs, oldest first, for a pass rate line over time."""
    found = [
        r
        for r in await _eval_runs()
        if r.started_at >= since and r.status != "running" and (not kind or r.kind == kind)
    ]
    return found[:limit][::-1]


async def eval_kinds() -> list[str]:
    return sorted({r.kind for r in await _eval_runs()})


Marks = tuple[set[uuid.UUID | None], set[uuid.UUID | None]]
_NO_MARKS: Marks = (set(), set())


async def _no_marks() -> Marks:
    return _NO_MARKS


async def _eval_marks() -> Marks:
    """The people and jobs that evals made, so the other views can leave them out."""
    runs = await _eval_runs()
    return (
        {_uuid(u) for r in runs for u in r.made_users} - {None},
        {_uuid(j) for r in runs for j in r.made_jobs} - {None},
    )


def _is_eval(row: Row, marks: Marks) -> bool:
    users, jobs = marks
    return row.user_id in users or (row.job_id or row.id) in jobs


# --- erasing a person ---------------------------------------------------------------

DELETE_AT_ONCE = 1000


async def delete_for_user(user_id: uuid.UUID) -> None:
    """Asks LangSmith to delete everything recorded about the person, eval scores of their
    chats too. LangSmith accepts it at once and removes the data soon after."""
    if not active():
        return
    for project in (config.langsmith_project, config.langsmith_evals_project):
        mine = _is("user_id", str(user_id))
        rows = await _list(mine, lambda run: Row(trace=str(run.trace_id)), project=project)
        traces = sorted({r.trace for r in rows})
        project_id = _project_ids.get(project)
        for i in range(0, len(traces), DELETE_AT_ONCE):
            body = {"session_id": project_id, "trace_ids": traces[i : i + DELETE_AT_ONCE]}
            send = partial(client().request_with_retries, "POST", "/runs/delete", json=body)
            await _guard(partial(asyncio.to_thread, send))
