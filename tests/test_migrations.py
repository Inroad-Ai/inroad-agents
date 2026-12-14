"""The agents schema: every table in `agents`, every one with a required
user_id, and nothing created anywhere else."""

from __future__ import annotations

import asyncpg

from tests.conftest import plain_dsn

TABLES = {
    "plans",
    "missions",
    "artifacts",
    "memory_facts",
    "episodes",
    "goal_events",
    "conversations",
}


async def _fetch(url: str, sql: str, *args: object) -> list[asyncpg.Record]:
    conn = await asyncpg.connect(plain_dsn(url))
    try:
        return await conn.fetch(sql, *args)
    finally:
        await conn.close()


async def test_upgrade_creates_tables_in_agents_schema(test_database_url):
    rows = await _fetch(
        test_database_url,
        "SELECT table_name FROM information_schema.tables WHERE table_schema = 'agents'",
    )
    assert {r["table_name"] for r in rows} >= TABLES


async def test_every_table_has_non_null_user_id(test_database_url):
    rows = await _fetch(
        test_database_url,
        "SELECT table_name, is_nullable FROM information_schema.columns "
        "WHERE table_schema = 'agents' AND column_name = 'user_id'",
    )
    nullable = {r["table_name"]: r["is_nullable"] for r in rows}
    assert {name: nullable.get(name) for name in TABLES} == dict.fromkeys(TABLES, "NO")


async def test_migrations_touch_no_other_schema(test_database_url):
    rows = await _fetch(
        test_database_url,
        "SELECT table_schema, table_name FROM information_schema.tables "
        "WHERE table_name = ANY($1::text[]) AND table_schema <> 'agents'",
        sorted(TABLES),
    )
    assert rows == []
