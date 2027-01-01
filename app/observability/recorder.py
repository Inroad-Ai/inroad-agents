"""Opens and closes steps: the job at the top, then child agents, tools, data
calls and approvals under it. Outside a job nothing is recorded, so code run
on its own (tests, scripts) behaves exactly as before."""

from __future__ import annotations

import asyncio
import functools
import inspect
import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from contextvars import Context
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, ParamSpec, TypeVar

from app.core.logging import exception_fields
from app.observability.context import Job, StepRef, current_job, current_step, identity_of
from app.observability.langsmith_write import active
from app.observability.writer import jsonable, writer

logger = logging.getLogger(__name__)

P = ParamSpec("P")
R = TypeVar("R")

IDENTITY_SECONDS = 5.0
_lookups: set[asyncio.Task[None]] = set()


@dataclass
class StepHandle:
    """What the code inside a step may add before it closes. `output` may be a function
    that makes it: it runs only when the step is recorded, and may fail without harm."""

    output: Any = None
    meta: dict[str, Any] = field(default_factory=dict)
    failed: str | None = None


@dataclass(frozen=True)
class JobSpec:
    user_id: uuid.UUID | None
    thread_kind: str | None = None
    thread_id: str | None = None
    plan_id: uuid.UUID | None = None
    turn_id: str | None = None
    journey: str | None = None
    approval_id: str | None = None
    input: Any = None
    goal_id: uuid.UUID | str | None = None
    parent_thread_id: str | None = None


def _uuid(value: uuid.UUID | str | None) -> uuid.UUID | None:
    if value is None or isinstance(value, uuid.UUID):
        return value
    try:
        return uuid.UUID(value)
    except ValueError:
        return None


def _now() -> datetime:
    return datetime.now(UTC)


def _job_fields(job: Job) -> dict[str, Any]:
    return {
        "job_id": job.id,
        "job_kind": job.kind,
        "user_id": job.user_id,
        "user_name": job.user_name,
        "user_email": job.user_email,
        "journey": job.journey,
        "thread_kind": job.thread_kind,
        "thread_id": job.thread_id,
        "parent_thread_id": job.parent_thread_id,
        "plan_id": job.plan_id,
        "turn_id": job.turn_id,
        "goal_id": job.goal_id,
        "goal_title": job.goal_title,
    }


def _saved(value: Any) -> Any:
    """A JSON copy of a value, or of what a function makes. Recording never fails a run."""
    try:
        return jsonable(value() if callable(value) else value)
    except Exception as exc:  # noqa: BLE001 - the work being recorded goes on
        logger.warning("observability.not_saved", extra={"extra_fields": exception_fields(exc)})
        return None


def _open(
    job: Job,
    *,
    step_id: uuid.UUID,
    parent_id: uuid.UUID | None,
    kind: str,
    name: str,
    started_at: datetime,
    status: str = "running",
    mission_id: str | None = None,
    approval_id: str | None = None,
    input: Any = None,
) -> None:
    writer.open_step(
        {
            "id": step_id,
            "parent_id": parent_id,
            "kind": kind,
            "name": name[:200],
            "status": status,
            "error": None,
            "mission_id": mission_id,
            "approval_id": approval_id,
            "started_at": started_at,
            "ended_at": started_at if status != "running" else None,
            "latency_ms": 0 if status != "running" else None,
            "input": _saved(input),
            "output": None,
            "meta": None,
            **_job_fields(job),
        }
    )


def _close(
    step_id: uuid.UUID,
    started: float,
    status: str,
    error: str | None,
    handle: StepHandle,
    extra: dict[str, Any] | None = None,
) -> None:
    writer.close_step(
        step_id,
        {
            "status": status,
            "error": error,
            "ended_at": _now(),
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "output": _saved(handle.output),
            "meta": _saved(handle.meta) or None,
            **(extra or {}),
        },
    )


@asynccontextmanager
async def job(kind: str, spec: JobSpec) -> AsyncIterator[StepHandle]:
    """The top of one job's tree. Ends failed when the block raises or the job
    reported an error to the person (mark_job_error). A no-op while recording is off."""
    handle = StepHandle()
    if not active():
        yield handle
        return
    name, email = identity_of(spec.user_id)
    # A job started inside another job of the same thread (the summary written
    # after a chat turn) belongs to that turn and goal.
    outer = current_job.get()
    same = outer if outer and spec.thread_id and outer.thread_id == spec.thread_id else None
    current = Job(
        id=uuid.uuid4(),
        kind=kind,
        user_id=spec.user_id,
        thread_kind=spec.thread_kind,
        thread_id=spec.thread_id,
        plan_id=spec.plan_id,
        turn_id=spec.turn_id or (same.turn_id if same else None),
        journey=spec.journey or (same.journey if same else None),
        parent_thread_id=spec.parent_thread_id,
        goal_id=_uuid(spec.goal_id) or (same.goal_id if same else None),
        goal_title=same.goal_title if same else None,
        user_name=name,
        user_email=email,
    )
    started = time.perf_counter()
    _open(
        current,
        step_id=current.id,
        parent_id=None,
        kind="job",
        name=kind,
        started_at=_now(),
        approval_id=spec.approval_id,
        input=spec.input,
    )
    job_token = current_job.set(current)
    step_token = current_step.set(StepRef(current.id, kind))
    status, error = "done", None
    try:
        yield handle
    except BaseException as exc:
        status, error = "failed", type(exc).__name__
        raise
    finally:
        current_step.reset(step_token)
        current_job.reset(job_token)
        if status == "done" and (current.error or handle.failed):
            status, error = "failed", current.error or handle.failed
        # Facts learned during the job (journey, name, email) are written on close.
        late = {
            "journey": current.journey,
            "plan_id": current.plan_id,
            "user_name": current.user_name,
            "user_email": current.user_email,
            "goal_id": current.goal_id,
            "goal_title": current.goal_title,
        }
        _close(current.id, started, status, error, handle, late)


@asynccontextmanager
async def step(
    kind: str,
    name: str,
    *,
    input: Any = None,
    mission_id: str | None = None,
    approval_id: str | None = None,
) -> AsyncIterator[StepHandle]:
    """One child step under the current step. A no-op outside a job."""
    handle = StepHandle()
    current, parent = current_job.get(), current_step.get()
    if current is None:
        yield handle
        return
    step_id = uuid.uuid4()
    started = time.perf_counter()
    _open(
        current,
        step_id=step_id,
        parent_id=parent.id if parent else current.id,
        kind=kind,
        name=name,
        started_at=_now(),
        mission_id=mission_id or (parent.mission_id if parent else None),
        approval_id=approval_id,
        input=input,
    )
    token = current_step.set(
        StepRef(step_id, name, mission_id or (parent.mission_id if parent else None))
    )
    status, error = "done", None
    try:
        yield handle
    except BaseException as exc:
        status, error = "failed", type(exc).__name__
        raise
    finally:
        current_step.reset(token)
        if status == "done" and handle.failed:
            status, error = "failed", handle.failed
        _close(step_id, started, status, error, handle)


def skipped(kind: str, name: str, *, mission_id: str | None = None, reason: str = "") -> None:
    """A step that never ran, for example because an earlier step failed."""
    current, parent = current_job.get(), current_step.get()
    if current is None:
        return
    _open(
        current,
        step_id=uuid.uuid4(),
        parent_id=parent.id if parent else current.id,
        kind=kind,
        name=name,
        started_at=_now(),
        status="skipped",
        mission_id=mission_id,
        input={"reason": reason} if reason else None,
    )


def _learn_identity(arguments: dict[str, Any], user_id: uuid.UUID | None) -> None:
    """Asks whose work this is, beside the job: many jobs never read the person's context
    themselves, and no text is recorded while their name is unknown (langsmith_write.py).
    The job never waits for it."""
    capability = arguments.get("capability") or getattr(arguments.get("body"), "capability", None)
    if user_id is None or not capability or not active():
        return
    # An empty context, so the lookup is not recorded as a step of the job.
    task = asyncio.create_task(_look_up(user_id, capability), context=Context())
    _lookups.add(task)
    task.add_done_callback(_lookups.discard)


async def _look_up(user_id: uuid.UUID, capability: str) -> None:
    try:
        from app.core.deps import build_tools  # the connectors import this module

        tools = build_tools(capability)
        try:
            async with asyncio.timeout(IDENTITY_SECONDS):
                await tools.api.context(user_id)  # remembers the identity
        finally:
            await tools.aclose()
    except Exception as exc:  # noqa: BLE001 - the record then leaves the text out
        logger.warning(
            "observability.identity_unknown", extra={"extra_fields": exception_fields(exc)}
        )


def observed_job(
    kind: str,
    describe: Callable[[dict[str, Any]], JobSpec],
    result: Callable[[Any], str | None] | None = None,
) -> Callable[[Callable[P, Awaitable[R]]], Callable[P, Awaitable[R]]]:
    """Records every call of an async entry point as a job. `describe` maps the
    call's arguments to the job's ids; `result` may turn the return value into
    an error code, for entry points that report failure by return value."""

    def wrap(fn: Callable[P, Awaitable[R]]) -> Callable[P, Awaitable[R]]:
        signature = inspect.signature(fn)

        @functools.wraps(fn)
        async def run(*args: P.args, **kwargs: P.kwargs) -> R:
            try:
                bound = signature.bind(*args, **kwargs)
                bound.apply_defaults()
                spec = describe(dict(bound.arguments))
            except Exception as exc:  # noqa: BLE001 - never block the job itself
                logger.warning(
                    "observability.describe_failed",
                    extra={"extra_fields": {"job": kind, **exception_fields(exc)}},
                )
                return await fn(*args, **kwargs)
            _learn_identity(bound.arguments, spec.user_id)
            async with job(kind, spec) as handle:
                value = await fn(*args, **kwargs)
                handle.output = value if _plain(value) else None
                if result is not None:
                    handle.failed = result(value)
                return value

        return run

    return wrap


def observed_step(
    kind: str, name: str, output: Callable[[Any], Any] | None = None
) -> Callable[[Callable[P, Awaitable[R]]], Callable[P, Awaitable[R]]]:
    """Records every call of an async function as a step of the current job."""

    def wrap(fn: Callable[P, Awaitable[R]]) -> Callable[P, Awaitable[R]]:
        @functools.wraps(fn)
        async def run(*args: P.args, **kwargs: P.kwargs) -> R:
            async with step(kind, name) as handle:
                value = await fn(*args, **kwargs)
                if output:
                    handle.output = functools.partial(output, value)
                elif _plain(value):
                    handle.output = value
                return value

        return run

    return wrap


def _plain(value: Any) -> bool:
    return isinstance(value, str | int | float | bool | list | dict)


def approval_asked(approval_id: str, block: dict[str, Any]) -> None:
    """The person was asked to approve something. The decision comes in a later
    request, recorded as an `approval_decided` job with the same approval_id."""
    current, parent = current_job.get(), current_step.get()
    if current is None:
        return
    _open(
        current,
        step_id=uuid.uuid4(),
        parent_id=parent.id if parent else current.id,
        kind="approval",
        name=str(block.get("action") or "approval"),
        started_at=_now(),
        status="done",
        mission_id=parent.mission_id if parent else None,
        approval_id=approval_id,
        input=block,
    )


@dataclass
class OpenStep:
    id: uuid.UUID
    started: float


def open_child(kind: str, name: str, *, input: Any = None) -> OpenStep | None:
    """For callbacks that cannot wrap a block: open a step under the current one.
    The caller sets current_step itself while the step runs."""
    current, parent = current_job.get(), current_step.get()
    if current is None:
        return None
    opened = OpenStep(uuid.uuid4(), time.perf_counter())
    _open(
        current,
        step_id=opened.id,
        parent_id=parent.id if parent else current.id,
        kind=kind,
        name=name,
        started_at=_now(),
        mission_id=parent.mission_id if parent else None,
        input=input,
    )
    return opened


def close_child(opened: OpenStep, *, error: str | None = None, output: Any = None) -> None:
    _close(
        opened.id,
        opened.started,
        "failed" if error else "done",
        error,
        StepHandle(output=output),
    )
