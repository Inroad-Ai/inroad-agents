"""Alembic must never see LangGraph's checkpoint tables: they are created by
the saver's own setup(), and an autogenerate that saw them would emit
drop_table for every user's chat history."""

from __future__ import annotations

import asyncio

from alembic.config import Config

from alembic import command
from app.core.checkpointer import open_checkpointer
from tests.conftest import _ALEMBIC_INI


async def _create_checkpoint_tables(url: str) -> None:
    async with open_checkpointer(url):
        pass


def test_alembic_check_is_clean_with_checkpoint_tables_present(test_database_url):
    # Sync on purpose: alembic's env.py runs its own asyncio.run().
    asyncio.run(_create_checkpoint_tables(test_database_url))
    config = Config(str(_ALEMBIC_INI))
    config.attributes["configure_url"] = test_database_url
    command.check(config)
