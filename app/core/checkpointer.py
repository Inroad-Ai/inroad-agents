"""The LangGraph checkpointer that holds Ask Inroad threads. It runs on
psycopg 3, with search_path pinned to `agents`: its table names are
unqualified, and without the pin `setup()` would create them in inroad-api's
`public` schema of the shared database."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from urllib.parse import urlsplit, urlunsplit

from fastapi import Request
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from app.core.models import SCHEMA
from app.core.settings import settings


def checkpointer_dsn(database_url: str) -> str:
    parts = urlsplit(database_url.replace("postgresql+asyncpg://", "postgresql://", 1))
    search_path = f"options=-csearch_path%3D{SCHEMA}"
    query = f"{parts.query}&{search_path}" if parts.query else search_path
    return urlunsplit(parts._replace(query=query))


@asynccontextmanager
async def open_checkpointer(
    database_url: str | None = None,
) -> AsyncIterator[AsyncPostgresSaver]:
    """Opens the saver and creates its tables if missing (idempotent)."""
    dsn = checkpointer_dsn(database_url or settings.database_url)
    async with AsyncPostgresSaver.from_conn_string(dsn) as saver:
        await saver.setup()
        yield saver


async def delete_threads(saver: AsyncPostgresSaver, thread_ids: Iterable[str]) -> None:
    for thread_id in thread_ids:
        await saver.adelete_thread(thread_id)


def get_checkpointer(request: Request) -> AsyncPostgresSaver:
    """The saver the app opened at startup (overridden in tests)."""
    saver: AsyncPostgresSaver = request.app.state.checkpointer
    return saver
