from __future__ import annotations

import uuid

from pydantic import BaseModel, Field


class PlanCreate(BaseModel):
    user_id: uuid.UUID
    goal_id: uuid.UUID
    run_id: uuid.UUID | None = None
    journey: str = Field(max_length=40)
    kind: str = Field(max_length=60)
    trigger: str = Field(default="run_started", max_length=40)
    capability: str | None = Field(default=None, max_length=100)
    # What a person pressed or asked for this time: a suggestion's objective.
    request: str | None = Field(default=None, min_length=8, max_length=300)


class PlanCreated(BaseModel):
    plan_id: uuid.UUID
