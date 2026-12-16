from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from app.projects.models import Project
from app.projects.service import STEPS


class ProjectCreate(BaseModel):
    user_id: uuid.UUID
    goal_id: uuid.UUID
    request: str = Field(min_length=2, max_length=500)
    capability: str | None = Field(default=None, max_length=100)


class ProjectAction(BaseModel):
    user_id: uuid.UUID
    capability: str | None = Field(default=None, max_length=100)


class Step(BaseModel):
    id: str
    label: str
    # Waits for the person: only review does.
    asks: bool
    state: str = "pending"


def steps_for(project: Project | None = None) -> list[Step]:
    ids = [s for s, _ in STEPS]
    current = ids.index(project.step) if project else -1
    out = []
    for i, (step, label) in enumerate(STEPS):
        state = "pending"
        if project is not None:
            if i < current or project.status == "done":
                state = "done"
            elif i == current:
                state = {"running": "running", "paused": "paused", "waiting": "waiting"}.get(
                    project.status, project.status
                )
        out.append(Step(id=step, label=label, asks=step == "review", state=state))
    return out


class ProjectOut(BaseModel):
    id: uuid.UUID
    goal_id: uuid.UUID
    name: str
    request: str
    status: str
    step: str
    note: str | None
    companies: list[dict[str, Any]]
    steps: list[Step]
    created_at: datetime
    approved_at: datetime | None

    @classmethod
    def of(cls, project: Project) -> ProjectOut:
        return cls(
            id=project.id,
            goal_id=project.goal_id,
            name=project.name,
            request=project.request,
            status=project.status,
            step=project.step,
            note=project.note,
            companies=project.companies,
            steps=steps_for(project),
            created_at=project.created_at,
            approved_at=project.approved_at,
        )


class ProjectList(BaseModel):
    items: list[ProjectOut]


class Preview(BaseModel):
    name: str
    steps: list[Step]
    # The search the find step would run: sub-agent and brief per mission.
    search: list[dict[str, Any]]
    planned_by: str
