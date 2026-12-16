"""One turn at a time per thread. Two turns (or a turn and an approval)
writing one checkpoint thread would fork it and lose messages."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from redis.asyncio import Redis

# Longer than any turn (bounded by the recursion limit and model timeouts).
LOCK_SECONDS = 5 * 60


@asynccontextmanager
async def thread_lock(redis: Redis, thread_id: str) -> AsyncIterator[bool]:
    key, token = f"agents:thread-lock:{thread_id}", uuid.uuid4().hex
    acquired = bool(await redis.set(key, token, nx=True, ex=LOCK_SECONDS))
    try:
        yield acquired
    finally:
        if acquired and (await redis.get(key)) in (token, token.encode()):
            await redis.delete(key)
