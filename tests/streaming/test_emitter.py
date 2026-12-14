from __future__ import annotations

import logging

import pytest
from redis.asyncio import Redis

from app.streaming.emitter import Emitter
from app.streaming.log import EventLog


async def test_tool_context_emits_started_then_completed_with_summary(log):
    emitter = Emitter(log, "t1")
    async with emitter.tool("company_search", "Searching our company data", "fintech, Lahore") as t:
        t.done("Found 24 companies", sources=24)
    started, completed = await log.read_after("t1", 0)
    assert (started.type, started.label, started.args_summary) == (
        "tool.started",
        "Searching our company data",
        "fintech, Lahore",
    )
    assert (completed.type, completed.summary, completed.sources) == (
        "tool.completed",
        "Found 24 companies",
        24,
    )
    assert completed.duration_ms >= 0


async def test_tool_context_emits_failed_and_reraises(log):
    emitter = Emitter(log, "t1")
    with pytest.raises(RuntimeError):
        async with emitter.tool("company_search", "Searching", ""):
            raise RuntimeError("boom")
    events = await log.read_after("t1", 0)
    assert [e.type for e in events] == ["tool.started", "tool.failed"]
    assert events[1].reason == "tool_error"
    assert "boom" not in events[1].model_dump_json()


async def test_mission_context_emits_started_then_completed(log):
    emitter = Emitter(log, "p1")
    async with emitter.mission("m1", "company_scout", "Finding companies") as m:
        m.done("12 candidates")
    assert [e.type for e in await log.read_after("p1", 0)] == [
        "mission.started",
        "mission.completed",
    ]


async def test_emit_survives_redis_down(caplog):
    dead = EventLog(Redis.from_url("redis://127.0.0.1:1/0"))
    emitter = Emitter(dead, "t1")
    with caplog.at_level(logging.WARNING):
        async with emitter.tool("x", "X", "") as t:
            t.done("ok")
    warnings = [r for r in caplog.records if r.getMessage() == "streaming.emit_failed"]
    assert len(warnings) == 1
