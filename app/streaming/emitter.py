"""Emits live events around every tool and mission call. Progress is a
courtesy, never a dependency: a Redis failure is logged once and the work
it reports on carries on."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from redis.exceptions import RedisError

from app.core.logging import exception_fields
from app.observability.context import mark_job_error
from app.observability.recorder import approval_asked
from app.streaming.events import (
    ApprovalRequired,
    ErrorEvent,
    Event,
    MissionCompleted,
    MissionFailed,
    MissionStarted,
    ResultsFound,
    ToolCompleted,
    ToolFailed,
    ToolProgress,
    ToolStarted,
)
from app.streaming.log import EventLog

logger = logging.getLogger(__name__)


class _Outcome:
    def __init__(self, report: Any = None) -> None:
        self.summary = ""
        self.sources = 0
        self._report = report

    async def update(self, detail: str) -> None:
        """A step of a long tool call, shown live under its label."""
        if self._report is not None:
            await self._report(detail)

    def done(self, summary: str, sources: int = 0) -> None:
        self.summary = summary
        self.sources = sources


def _ms_since(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


class Emitter:
    def __init__(self, log: EventLog, stream_key: str, *, emit_timeout_s: float = 1.0) -> None:
        self._log = log
        self._stream_key = stream_key
        self._timeout = emit_timeout_s
        self._broken = False

    @property
    def stream_key(self) -> str:
        return self._stream_key

    async def emit(self, event: Event) -> None:
        # The job's record (app/observability) sees what the person sees: an error ends
        # the job as failed, an approval request is a step of the job.
        if isinstance(event, ErrorEvent):
            mark_job_error(event.code)
        elif isinstance(event, ApprovalRequired):
            approval_asked(event.approval_id, event.block)
        # After one failure this emitter stops trying: an unreachable Redis
        # would otherwise cost every later event a full timeout.
        if self._broken:
            return
        try:
            await asyncio.wait_for(self._log.append(self._stream_key, event), self._timeout)
        except (RedisError, OSError) as exc:  # TimeoutError is an OSError
            if not self._broken:
                self._broken = True
                logger.warning(
                    "streaming.emit_failed", extra={"extra_fields": exception_fields(exc)}
                )

    async def found(self, mission_id: str, items: list[dict[str, Any]]) -> None:
        await self.emit(ResultsFound(mission_id=mission_id, items=items))

    @asynccontextmanager
    async def tool(self, name: str, label: str, args_summary: str) -> AsyncIterator[_Outcome]:
        await self.emit(ToolStarted(tool=name, label=label, args_summary=args_summary))

        async def report(detail: str) -> None:
            await self.emit(ToolProgress(tool=name, label=label, detail=detail[:200]))

        started, outcome = time.perf_counter(), _Outcome(report)
        try:
            yield outcome
        except Exception:
            # Only a fixed reason goes out: exception text can echo user data or internals.
            await self.emit(
                ToolFailed(
                    tool=name, label=label, reason="tool_error", duration_ms=_ms_since(started)
                )
            )
            raise
        await self.emit(
            ToolCompleted(
                tool=name,
                label=label,
                summary=outcome.summary,
                sources=outcome.sources,
                duration_ms=_ms_since(started),
            )
        )

    @asynccontextmanager
    async def mission(self, mission_id: str, agent: str, label: str) -> AsyncIterator[_Outcome]:
        await self.emit(MissionStarted(mission_id=mission_id, agent=agent, label=label))
        started, outcome = time.perf_counter(), _Outcome()
        try:
            yield outcome
        except Exception:
            await self.emit(
                MissionFailed(
                    mission_id=mission_id,
                    agent=agent,
                    label=label,
                    reason="mission_error",
                    duration_ms=_ms_since(started),
                )
            )
            raise
        await self.emit(
            MissionCompleted(
                mission_id=mission_id,
                agent=agent,
                label=label,
                summary=outcome.summary,
                duration_ms=_ms_since(started),
            )
        )
