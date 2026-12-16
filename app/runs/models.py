"""Plans the super agent writes, the missions in them, and the typed results
(artifacts) sub-agents hand to each other."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import CheckConstraint, ForeignKey, Index, Integer, Text, text
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TIMESTAMP, UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.core.models import Base, in_list

PLAN_STATUSES = ("pending", "running", "completed", "failed", "cancelled")
MISSION_STATUSES = ("pending", "running", "completed", "failed", "cancelled", "skipped")


class Plan(Base):
    __tablename__ = "plans"
    __table_args__ = (
        CheckConstraint(in_list("status", PLAN_STATUSES), name="plans_status_check"),
        Index("plans_user_created_idx", "user_id", "created_at"),
        Index("plans_status_lease_idx", "status", "lease_expires_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    goal_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True))
    api_run_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True))
    trigger: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default="pending")
    budget: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, server_default="{}")
    plan: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, server_default="{}")
    planner_model: Mapped[str | None] = mapped_column(Text)
    goal_intent_version: Mapped[int | None] = mapped_column(Integer)
    lease_expires_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True))
    error_code: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), nullable=False, server_default=text("now()")
    )


class Mission(Base):
    __tablename__ = "missions"
    __table_args__ = (
        CheckConstraint(in_list("status", MISSION_STATUSES), name="missions_status_check"),
        Index("missions_user_created_idx", "user_id", "created_at"),
        Index("missions_plan_idx", "plan_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    plan_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("plans.id", ondelete="CASCADE"), nullable=False
    )
    agent: Mapped[str] = mapped_column(Text, nullable=False)
    brief: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, server_default="{}")
    after: Mapped[list[str]] = mapped_column(ARRAY(Text), nullable=False, server_default="{}")
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default="pending")
    attempt: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    cost: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, server_default="{}")
    output_artifact_ids: Mapped[list[uuid.UUID]] = mapped_column(
        ARRAY(UUID(as_uuid=True)), nullable=False, server_default="{}"
    )
    error_code: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), nullable=False, server_default=text("now()")
    )


class Artifact(Base):
    __tablename__ = "artifacts"
    __table_args__ = (
        Index("artifacts_user_created_idx", "user_id", "created_at"),
        Index("artifacts_user_kind_key_idx", "user_id", "kind", "key"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    plan_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("plans.id", ondelete="SET NULL")
    )
    kind: Mapped[str] = mapped_column(Text, nullable=False)
    # Reuse key, e.g. a company domain, so research is shared across goals and runs.
    key: Mapped[str | None] = mapped_column(Text)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, server_default="{}")
    sources: Mapped[list[Any]] = mapped_column(JSONB, nullable=False, server_default="[]")
    produced_by: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), nullable=False, server_default=text("now()")
    )
