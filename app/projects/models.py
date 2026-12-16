"""Projects: a piece of work the person asked for ("Find 10 more companies
like Ledgerline"), run in the background step by step, stopping for their
approval at the end. Nothing is ever sent from a project."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import CheckConstraint, Index, Text, text
from sqlalchemy.dialects.postgresql import JSONB, TIMESTAMP, UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.core.models import Base, in_list

PROJECT_STATUSES = ("running", "paused", "waiting", "done", "failed")
PROJECT_STEPS = ("find", "research", "people", "draft", "review")


class Project(Base):
    __tablename__ = "projects"
    __table_args__ = (
        CheckConstraint(in_list("status", PROJECT_STATUSES), name="projects_status_check"),
        CheckConstraint(in_list("step", PROJECT_STEPS), name="projects_step_check"),
        Index("projects_user_created_idx", "user_id", "created_at"),
        Index("projects_status_idx", "status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    goal_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    request: Mapped[str] = mapped_column(Text, nullable=False)
    journey: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default="running")
    step: Mapped[str] = mapped_column(Text, nullable=False, server_default="find")
    plan_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True))
    # The companies the find step saved, then what each later step learned about them.
    companies: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB, nullable=False, server_default="[]"
    )
    note: Mapped[str | None] = mapped_column(Text)
    error_code: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), nullable=False, server_default=text("now()")
    )
    updated_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), nullable=False, server_default=text("now()")
    )
    step_started_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), nullable=False, server_default=text("now()")
    )
    approved_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True))
