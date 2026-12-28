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


class AttachedSheet(BaseModel):
    name: str = Field(max_length=100)
    columns: list[str] = Field(max_length=50)
    rows: list[list[str | int | float | None]] = Field(max_length=5000)


class AttachedFile(BaseModel):
    """What inroad-api read from a file the person attached."""

    id: uuid.UUID
    name: str = Field(min_length=1, max_length=200)
    kind: Literal["document", "sheet", "image"]
    text: str = Field(default="", max_length=200_000)
    sheets: list[AttachedSheet] = Field(default_factory=list, max_length=20)
    # What was left out when it was read, for the person.
    note: str = Field(default="", max_length=1000)


class MessageIn(BaseModel):
    user_id: uuid.UUID
    text: str = Field(min_length=1, max_length=4000)
    goal_id: uuid.UUID | None = None
    viewing: Viewing | None = None
    files: list[AttachedFile] = Field(default_factory=list, max_length=5)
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
    # Names of the files a person's message carried.
    files: list[str] = Field(default_factory=list)


class History(BaseModel):
    items: list[HistoryMessage]
