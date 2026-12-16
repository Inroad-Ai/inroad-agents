"""Declarative base for this service's own tables, all in the `agents`
schema. Each feature's models.py builds on it; app/models.py imports them
all for Alembic."""

from __future__ import annotations

from sqlalchemy import MetaData
from sqlalchemy.orm import DeclarativeBase

SCHEMA = "agents"


class Base(DeclarativeBase):
    metadata = MetaData(schema=SCHEMA)


def in_list(column: str, values: tuple[str, ...]) -> str:
    """Renders a CHECK constraint's `column IN (...)` clause."""
    joined = ", ".join(f"'{value}'" for value in values)
    return f"{column} in ({joined})"
