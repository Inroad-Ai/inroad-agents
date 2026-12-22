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


# INCR and XADD in one script: done as two calls, concurrent emitters can reach
# XADD out of seq order, and Redis rejects the lower id, losing that event.
_APPEND = """
local seq = redis.call('INCR', KEYS[2])
redis.call('XADD', KEYS[1], seq .. '-0', 'e', ARGV[1])
redis.call('EXPIRE', KEYS[1], ARGV[2])
redis.call('EXPIRE', KEYS[2], ARGV[2])
return seq
"""


def _seq(entry_id: bytes | str) -> int:
    raw = entry_id.decode() if isinstance(entry_id, bytes) else entry_id
    return int(raw.split("-")[0])


def _decode(entries: list[tuple[Any, dict[bytes, bytes]]]) -> list[Event]:
    return [
        EventAdapter.validate_json(fields[_FIELD]).model_copy(update={"seq": _seq(entry_id)})
        for entry_id, fields in entries
    ]


class EventLog:
    def __init__(self, redis: Redis) -> None:
        self._redis = self.redis = redis
        self._append = redis.register_script(_APPEND)

    async def append(self, stream_key: str, event: Event) -> int:
        """The seq is the entry id; the stored JSON carries none."""
        key = _key(stream_key)
        body = event.model_copy(update={"seq": None}).model_dump_json()
        return int(await self._append(keys=[key, f"{key}:seq"], args=[body, TTL_SECONDS]))

    async def read_after(self, stream_key: str, after_seq: int) -> list[Event]:
        return _decode(await self._redis.xrange(_key(stream_key), min=f"({after_seq}-0"))

    async def tail(self, stream_key: str, after_seq: int, block_ms: int) -> list[Event]:
        result = await self._redis.xread({_key(stream_key): f"{after_seq}-0"}, block=block_ms)
        return _decode(result[0][1]) if result else []

    async def exists(self, stream_key: str) -> bool:
        return bool(await self._redis.exists(_key(stream_key)))

    async def latest(self, stream_key: str) -> Event | None:
        last = await self._redis.xrevrange(_key(stream_key), count=1)
        return _decode(last)[0] if last else None

    async def bounds(self, stream_key: str) -> tuple[int, int] | None:
        """(oldest, newest) seq still kept, or None for an empty stream."""
        key = _key(stream_key)
        first = await self._redis.xrange(key, count=1)
        last = await self._redis.xrevrange(key, count=1)
        if not first or not last:
            return None
        return int(first[0][0].split(b"-")[0]), int(last[0][0].split(b"-")[0])
