"""The LangGraph checkpointer lives in the agents schema, never in inroad-api's
public schema, and deletes exactly the threads it is given."""

from __future__ import annotations

import asyncpg
from langgraph.checkpoint.base import empty_checkpoint
from psycopg.conninfo import conninfo_to_dict

from app.core.checkpointer import checkpointer_dsn, delete_threads, open_checkpointer
from tests.conftest import plain_dsn


def test_dsn_sets_agents_search_path():
    assert (
        checkpointer_dsn("postgresql+asyncpg://u:p@h:5432/inroad")
        == "postgresql://u:p@h:5432/inroad?options=-csearch_path%3Dagents"
    )


def test_dsn_keeps_existing_query():
    assert (
        checkpointer_dsn("postgresql+asyncpg://u:p@h:5432/inroad?sslmode=disable")
        == "postgresql://u:p@h:5432/inroad?sslmode=disable&options=-csearch_path%3Dagents"
    )


async def _schemas_with_checkpoints(url: str) -> set[str]:
    conn = await asyncpg.connect(plain_dsn(url))
    try:
        rows = await conn.fetch(
            "SELECT table_schema FROM information_schema.tables WHERE table_name = 'checkpoints'"
        )
    finally:
        await conn.close()
    return {r["table_schema"] for r in rows}


def test_dsn_turns_asyncpg_ssl_into_libpq_sslmode():
    # One DATABASE_URL feeds both drivers: asyncpg reads ssl=, libpq only sslmode=.
    dsn = checkpointer_dsn("postgresql+asyncpg://u:p@h:5432/inroad?ssl=require")

    assert conninfo_to_dict(dsn)["sslmode"] == "require"


async def test_setup_creates_tables_only_in_agents(test_database_url):
    async with open_checkpointer(test_database_url):
        pass
    assert await _schemas_with_checkpoints(test_database_url) == {"agents"}


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}


async def test_delete_threads_removes_only_given_threads(test_database_url):
    async with open_checkpointer(test_database_url) as saver:
        for thread in ("t-keep", "t-drop"):
            await saver.aput(_config(thread), empty_checkpoint(), {}, {})

        await delete_threads(saver, ["t-drop"])

        assert await saver.aget_tuple(_config("t-drop")) is None
        assert await saver.aget_tuple(_config("t-keep")) is not None
        await delete_threads(saver, ["t-keep"])


async def test_saver_survives_a_dropped_connection(test_database_url):
    async with open_checkpointer(test_database_url) as saver:
        await saver.aput(_config("t-reconnect"), empty_checkpoint(), {}, {})
        conn = await asyncpg.connect(plain_dsn(test_database_url))
        try:
            await conn.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                "WHERE datname = current_database() AND pid <> pg_backend_pid()"
            )
        finally:
            await conn.close()
        assert await saver.aget_tuple(_config("t-reconnect")) is not None
        await delete_threads(saver, ["t-reconnect"])
