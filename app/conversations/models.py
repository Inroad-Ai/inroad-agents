"""Ask Introlee threads. Messages and graph state live in the LangGraph
checkpointer under `thread_id`; this row ties the thread to its user."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    CheckConstraint,
    ForeignKey,
    Index,
    Integer,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, TIMESTAMP, UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.core.models import Base, in_list

FILE_KINDS = ("document", "sheet", "image")


class Conversation(Base):
    __tablename__ = "conversations"
    __table_args__ = (Index("conversations_user_created_idx", "user_id", "created_at"),)

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    thread_id: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    title: Mapped[str] = mapped_column(Text, nullable=False, server_default="")
    summary: Mapped[str | None] = mapped_column(Text)
    # Draft and approval cards shown live, each {"after": turn, "event": {...}}.
    cards: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB, nullable=False, server_default=text("'[]'::jsonb")
    )
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), nullable=False, server_default=text("now()")
    )
    updated_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), nullable=False, server_default=text("now()")
    )


class ConversationFile(Base):
    """What was read from a file attached in a thread, never the file itself. It goes with
    its conversation, however that is deleted."""

    __tablename__ = "conversation_files"
    __table_args__ = (
        CheckConstraint(in_list("kind", FILE_KINDS), name="conversation_files_kind_check"),
        # A message sent again carries the same upload, kept once.
        UniqueConstraint("conversation_id", "upload_id", name="conversation_files_upload_key"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False
    )
    upload_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    # Its place in the thread: the model calls the first file f1.
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    kind: Mapped[str] = mapped_column(Text, nullable=False)
    outline: Mapped[str] = mapped_column(Text, nullable=False, server_default="")
    note: Mapped[str] = mapped_column(Text, nullable=False, server_default="")
    # Each {"name", "columns", "rows"}.
    sheets: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB, nullable=False, server_default=text("'[]'::jsonb")
    )
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), nullable=False, server_default=text("now()")
    )
    # Last: from here on the name hides sqlalchemy's text().
    text: Mapped[str] = mapped_column(Text, nullable=False, server_default="")
