"""The LangGraph checkpointer that holds Ask Introlee threads. It runs on
psycopg 3, with search_path pinned to `agents`: its table names are
unqualified, and without the pin `setup()` would create them in inroad-api's
`public` schema of the shared database."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from urllib.parse import urlsplit, urlunsplit

from fastapi import Request
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.core.models import SCHEMA
from app.core.settings import settings

# Created by the saver's own setup(), outside Alembic; alembic/env.py hides them
# from autogenerate, which would otherwise emit drop_table for every chat history.
CHECKPOINT_TABLES = frozenset(
    {"checkpoints", "checkpoint_blobs", "checkpoint_writes", "checkpoint_migrations"}
)


def checkpointer_dsn(database_url: str) -> str:
    parts = urlsplit(database_url.replace("postgresql+asyncpg://", "postgresql://", 1))
    search_path = f"options=-csearch_path%3D{SCHEMA}"
    # asyncpg (SQLAlchemy) takes ssl=<mode>, libpq only sslmode=<mode>.
    params = [re.sub(r"^ssl=", "sslmode=", p) for p in parts.query.split("&") if p]
    query = "&".join([*params, search_path])
    return urlunsplit(parts._replace(query=query))


@asynccontextmanager
async def open_checkpointer(
    database_url: str | None = None,
) -> AsyncIterator[AsyncPostgresSaver]:
    """Opens the saver on a pool that checks each connection before handing it
    out, so a Postgres restart costs one reconnect instead of every chat until
    the process restarts. Creates its tables if missing (idempotent)."""
    pool = AsyncConnectionPool(
        checkpointer_dsn(database_url or settings.database_url),
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
            "application_name": "inroad-agents-checkpointer",
        },
        min_size=1,
        max_size=5,
        check=AsyncConnectionPool.check_connection,
        open=False,
    )
    await pool.open()
    try:
        saver = AsyncPostgresSaver(pool)  # type: ignore[arg-type]
        await saver.setup()
        yield saver
    finally:
        await pool.close()


async def delete_threads(saver: AsyncPostgresSaver, thread_ids: Iterable[str]) -> None:
    for thread_id in thread_ids:
        await saver.adelete_thread(thread_id)


def get_checkpointer(request: Request) -> AsyncPostgresSaver:
    """The saver the app opened at startup (overridden in tests)."""
    saver: AsyncPostgresSaver = request.app.state.checkpointer
    return saver
