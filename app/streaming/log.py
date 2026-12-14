"""One Redis Stream per chat turn or plan run. Entry ids are `<seq>-0` with
seq from a per-stream counter, so the SSE `id:` a browser sends back after a
reconnect maps straight onto a stream position."""

from __future__ import annotations

from typing import Any

from redis.asyncio import Redis

from app.streaming.events import Event, EventAdapter

TTL_SECONDS = 2 * 3600
_FIELD = b"e"


def _key(stream_key: str) -> str:
    return f"agents:events:{stream_key}"


def _decode(entries: list[tuple[Any, dict[bytes, bytes]]]) -> list[Event]:
    return [EventAdapter.validate_json(fields[_FIELD]) for _, fields in entries]


class EventLog:
    def __init__(self, redis: Redis) -> None:
        self._redis = redis

    async def append(self, stream_key: str, event: Event) -> int:
        key = _key(stream_key)
        seq = int(await self._redis.incr(f"{key}:seq"))
        stamped = event.model_copy(update={"seq": seq})
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.xadd(key, {_FIELD: stamped.model_dump_json()}, id=f"{seq}-0")
            pipe.expire(key, TTL_SECONDS)
            pipe.expire(f"{key}:seq", TTL_SECONDS)
            await pipe.execute()
        return seq

    async def read_after(self, stream_key: str, after_seq: int) -> list[Event]:
        return _decode(await self._redis.xrange(_key(stream_key), min=f"({after_seq}-0"))

    async def tail(self, stream_key: str, after_seq: int, block_ms: int) -> list[Event]:
        result = await self._redis.xread({_key(stream_key): f"{after_seq}-0"}, block=block_ms)
        return _decode(result[0][1]) if result else []

    async def bounds(self, stream_key: str) -> tuple[int, int] | None:
        """(oldest, newest) seq still kept, or None for an empty stream."""
        key = _key(stream_key)
        first = await self._redis.xrange(key, count=1)
        last = await self._redis.xrevrange(key, count=1)
        if not first or not last:
            return None
        return int(first[0][0].split(b"-")[0]), int(last[0][0].split(b"-")[0])
