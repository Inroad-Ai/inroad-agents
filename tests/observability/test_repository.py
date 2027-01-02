"""Read initialization is shared, while missing projects and failures remain retryable."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest

from app.observability import repository
from app.observability.config import config
from tests.observability.fake_langsmith import FakeLangSmith


async def test_concurrent_history_reads_only_find_the_project_once(
    langsmith: FakeLangSmith, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, released = threading.Event(), threading.Event()
    lookups: list[str] = []

    def read_project(*, project_name: str) -> SimpleNamespace:
        lookups.append(project_name)
        entered.set()
        assert released.wait(timeout=2)
        return SimpleNamespace(id="project-id")

    monkeypatch.setattr(langsmith, "read_project", read_project)
    reads = [asyncio.create_task(repository._project_id("history")) for _ in range(6)]
    try:
        assert await asyncio.to_thread(entered.wait, 2)
    finally:
        released.set()
    assert await asyncio.gather(*reads) == ["project-id"] * 6
    assert lookups == ["history"]


async def test_a_missing_project_can_appear_after_its_first_record(
    langsmith: FakeLangSmith,
) -> None:
    assert await repository._project_id("new-project") is None
    langsmith.projects["new-project"] = "new-id"
    assert await repository._project_id("new-project") == "new-id"


async def test_failed_project_discovery_does_not_block_the_next_read(
    langsmith: FakeLangSmith,
) -> None:
    langsmith.fail = TimeoutError("unavailable")
    with pytest.raises(TimeoutError):
        await repository._project_id("retry-project")
    langsmith.fail = None
    langsmith.projects["retry-project"] = "retry-id"
    assert await repository._project_id("retry-project") == "retry-id"


async def test_concurrent_history_reads_only_initialize_the_sdk_once(
    langsmith: FakeLangSmith, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, released = threading.Event(), threading.Event()
    initializations: list[bool] = []
    repository._project_ids[config.langsmith_project] = "project-id"

    class ColdClient:
        ready = False

        @property
        def runs(self) -> SimpleNamespace:
            if not self.ready:
                initializations.append(True)
                entered.set()
                assert released.wait(timeout=2)
                self.ready = True
            return langsmith.runs

    cold = ColdClient()
    monkeypatch.setattr(repository, "client", lambda: cold)

    async def read() -> list[object]:
        return [row async for row in repository._runs(repository._is("kind", "job"))]

    reads = [asyncio.create_task(read()) for _ in range(6)]
    try:
        assert await asyncio.to_thread(entered.wait, 2)
    finally:
        released.set()
    assert await asyncio.gather(*reads) == [[]] * 6
    assert initializations == [True]
    assert langsmith.queries == 6


async def test_cancelled_discovery_does_not_leave_initialization_locked(
    langsmith: FakeLangSmith, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, released = threading.Event(), threading.Event()

    def read_project(*, project_name: str) -> SimpleNamespace:
        entered.set()
        assert released.wait(timeout=2)
        return SimpleNamespace(id="project-id")

    monkeypatch.setattr(langsmith, "read_project", read_project)
    read = asyncio.create_task(repository._project_id("cancel-project"))
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        read.cancel()
        with pytest.raises(asyncio.CancelledError):
            await read
    finally:
        released.set()
    async with asyncio.timeout(2):
        assert await repository._project_id("cancel-project") == "project-id"
