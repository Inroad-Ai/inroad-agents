from __future__ import annotations

import asyncio
import json

from app.streaming.events import MessageDelta, TurnCompleted
from app.streaming.sse import sse_stream


async def _collect(stream, limit: int = 50) -> list[str]:
    chunks = []
    async for chunk in stream:
        chunks.append(chunk)
        if len(chunks) >= limit:
            break
    return chunks


def _ids(chunks: list[str]) -> list[int]:
    return [int(c.split("\n")[0].removeprefix("id: ")) for c in chunks if c.startswith("id: ")]


async def test_sse_replays_then_stops_on_terminal(log):
    await log.append("t1", MessageDelta(text="hi"))
    await log.append("t1", TurnCompleted(usage={}))
    chunks = await _collect(sse_stream(log, "t1", None))
    assert _ids(chunks) == [1, 2]
    first = json.loads(chunks[0].split("data: ", 1)[1])
    assert (first["type"], first["text"], first["seq"]) == ("message.delta", "hi", 1)


async def test_sse_resumes_after_last_event_id(log):
    for text in ("a", "b", "c"):
        await log.append("t1", MessageDelta(text=text))
    await log.append("t1", TurnCompleted(usage={}))
    assert _ids(await _collect(sse_stream(log, "t1", "2"))) == [3, 4]


async def test_sse_malformed_last_event_id_replays_all(log):
    await log.append("t1", MessageDelta(text="a"))
    await log.append("t1", TurnCompleted(usage={}))
    assert _ids(await _collect(sse_stream(log, "t1", "not-a-number"))) == [1, 2]


async def test_sse_future_last_event_id_tails_only(log):
    await log.append("t1", MessageDelta(text="old"))

    async def later():
        await asyncio.sleep(0.1)
        await log.append("t1", TurnCompleted(usage={}))

    task = asyncio.create_task(later())
    chunks = await _collect(sse_stream(log, "t1", "99", keepalive_s=0.05))
    await task
    assert _ids(chunks) == [2]


async def test_sse_sends_keepalive_when_idle(log):
    async def later():
        await asyncio.sleep(0.2)
        await log.append("t1", TurnCompleted(usage={}))

    task = asyncio.create_task(later())
    chunks = await _collect(sse_stream(log, "t1", None, keepalive_s=0.05))
    await task
    assert ": keep-alive\n\n" in chunks
    assert _ids(chunks) == [1]


async def test_sse_reconnect_after_terminal_ends_at_once(log):
    await log.append("t1", MessageDelta(text="a"))
    await log.append("t1", TurnCompleted(usage={}))
    chunks = await asyncio.wait_for(_collect(sse_stream(log, "t1", "2", keepalive_s=0.05)), 1)
    assert chunks == []


async def test_sse_stops_when_a_seen_stream_disappears(log, redis):
    await log.append("t1", MessageDelta(text="a"))

    async def expire():
        await asyncio.sleep(0.1)
        await redis.delete("agents:events:t1")

    task = asyncio.create_task(expire())
    chunks = await asyncio.wait_for(_collect(sse_stream(log, "t1", None, keepalive_s=0.05)), 2)
    await task
    assert _ids(chunks) == [1]
