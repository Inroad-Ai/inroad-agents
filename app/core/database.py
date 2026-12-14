"""Async SQLAlchemy engine and sessions. Routes get one through get_db; jobs
open their own from a SessionFactory."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Callable
from contextlib import AbstractAsyncContextManager
from datetime import datetime

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.settings import settings

engine = create_async_engine(settings.database_url, pool_pre_ping=True)

async_session_factory = async_sessionmaker(engine, expire_on_commit=False)

SessionFactory = Callable[[], AbstractAsyncContextManager[AsyncSession]]


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with async_session_factory() as session:
        yield session


async def db_clock(db: AsyncSession) -> datetime:
    """clock_timestamp(), not now(): the real current time even inside a
    long transaction, and one clock for every worker."""
    value: datetime = await db.scalar(select(func.clock_timestamp()))  # type: ignore[assignment]
    return value
