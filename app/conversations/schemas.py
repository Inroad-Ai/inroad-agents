from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class Viewing(BaseModel):
    """The company or person whose page is open while they ask."""

    kind: Literal["company", "person"]
    id: uuid.UUID
    name: str = Field(min_length=1, max_length=300)


class MessageIn(BaseModel):
    user_id: uuid.UUID
    text: str = Field(min_length=1, max_length=4000)
    goal_id: uuid.UUID | None = None
    viewing: Viewing | None = None
    capability: str | None = Field(default=None, max_length=100)


class ResumeIn(BaseModel):
    user_id: uuid.UUID
    approval_id: str = Field(min_length=1, max_length=100)
    decision: Literal["approve", "reject"]
    edits: dict[str, Any] | None = None
    capability: str | None = Field(default=None, max_length=100)


class ThreadOut(BaseModel):
    thread_id: str
    title: str
    updated_at: datetime


class ThreadList(BaseModel):
    items: list[ThreadOut]


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    text: str
    # The cards the answer showed, as the live events that made them.
    cards: list[dict[str, Any]] = Field(default_factory=list)


class History(BaseModel):
    items: list[HistoryMessage]
