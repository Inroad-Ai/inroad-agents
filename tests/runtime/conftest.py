from __future__ import annotations

import os
from collections.abc import AsyncGenerator

import pytest_asyncio
from redis.asyncio import Redis

from app.streaming.log import EventLog

TEST_REDIS_URL = os.environ.get("AGENTS_TEST_REDIS_URL", "redis://localhost:6379/14")


@pytest_asyncio.fixture
async def redis() -> AsyncGenerator[Redis, None]:
    client = Redis.from_url(TEST_REDIS_URL)
    await client.flushdb()
    try:
        yield client
    finally:
        await client.flushdb()
        await client.aclose()


@pytest_asyncio.fixture
async def log(redis: Redis) -> EventLog:
    return EventLog(redis)
