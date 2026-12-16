"""The steps of a background job, recorded as they happen so the page that
waits on it can show what is going on: each step running, then done with what
it found, or failed. The job decides where the list is kept (`write`)."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from app.core.logging import exception_fields

logger = logging.getLogger(__name__)

Writer = Callable[[list[dict[str, Any]]], Awaitable[None]]


@dataclass
class Step:
    detail: str | None = None


async def _nowhere(steps: list[dict[str, Any]]) -> None:
    return None


class StepLog:
    def __init__(self, write: Writer = _nowhere) -> None:
        self.steps: list[dict[str, Any]] = []
        self._write = write

    async def _set(self, index: int, **fields: Any) -> None:
        self.steps[index].update(fields)
        await self._write(self.steps)

    @asynccontextmanager
    async def step(self, label: str, *, optional: bool = False) -> AsyncIterator[Step]:
        """Shown running while the block runs, then done with `detail`. If the
        block raises, the step shows failed; an optional step then lets the
        job go on, any other re-raises."""
        self.steps.append({"label": label, "state": "running", "detail": None})
        index = len(self.steps) - 1
        await self._write(self.steps)
        handle = Step()
        try:
            yield handle
        except Exception as exc:
            await self._set(index, state="failed", detail="Could not finish this part")
            if not optional:
                raise
            logger.warning("job.step_failed", extra={"extra_fields": exception_fields(exc)})
            return
        await self._set(index, state="done", detail=handle.detail)


def counted(n: int, one: str, many: str | None = None) -> str:
    return f"{n} {one if n == 1 else (many or one + 's')}"
