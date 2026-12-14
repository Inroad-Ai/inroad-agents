from __future__ import annotations

from app.streaming.events import MessageDelta


async def test_append_assigns_rising_seq(log):
    seqs = [await log.append("t1", MessageDelta(text=str(i))) for i in range(3)]
    assert seqs == [1, 2, 3]


async def test_read_after_returns_only_newer(log):
    for i in range(3):
        await log.append("t1", MessageDelta(text=str(i)))
    events = await log.read_after("t1", 1)
    assert [(e.seq, e.text) for e in events] == [(2, "1"), (3, "2")]


async def test_streams_are_separate(log):
    await log.append("t1", MessageDelta(text="a"))
    await log.append("t2", MessageDelta(text="b"))
    assert [e.text for e in await log.read_after("t2", 0)] == ["b"]


async def test_stream_expires(log, redis):
    await log.append("t1", MessageDelta(text="a"))
    assert 0 < await redis.ttl("agents:events:t1") <= 7200


async def test_concurrent_appends_all_land_in_order(log, redis):
    import asyncio

    seqs = await asyncio.gather(*(log.append("t1", MessageDelta(text=str(i))) for i in range(50)))
    assert sorted(seqs) == list(range(1, 51))
    assert await redis.xlen("agents:events:t1") == 50
    assert [e.seq for e in await log.read_after("t1", 0)] == list(range(1, 51))
