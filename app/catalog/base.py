"""What every sub-agent is: a name, a plain label for live progress, a typed
brief, and a run function over shared context and upstream results."""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from app.connectors.inroad_api.tools import InroadApi
from app.connectors.sourcing.tools import Sourcing


@dataclass
class MissionContext:
    """Read-only context every mission gets (the ContextPack, trimmed per run)."""

    user_id: uuid.UUID
    goal: dict[str, Any]
    profile: dict[str, Any]
    saved_domains: frozenset[str]
    sourcing: Sourcing
    api: InroadApi
    run_id: uuid.UUID | None = None
    plan_id: uuid.UUID | None = None
    # Redis and the person's model keys, for agents that keep a result or write.
    redis: Any = None
    keys: Any = None
    # The run's allowance of live research, shared by its sessions.
    budget: Any = None
    # Shows what a mission has found before it ends. None where nobody is watching.
    on_found: Callable[[list[dict[str, Any]]], Awaitable[None]] | None = None


@dataclass
class MissionResult:
    items: list[dict[str, Any]]
    summary: str
    sources: int = 0
    extra: dict[str, Any] = field(default_factory=dict)
    failed: bool = False


RunFn = Callable[[MissionContext, Any, list[dict[str, Any]]], Awaitable[MissionResult]]


@dataclass(frozen=True)
class SubAgent:
    name: str
    label: str
    description: str
    brief_model: type[BaseModel]
    run: RunFn
    # For an agent that can run several times in one plan: a name for each run,
    # from its brief, so the steps a person sees are not all the same line.
    label_of: Callable[[Any], str] | None = None

    def step_label(self, brief: BaseModel) -> str:
        return self.label_of(brief) if self.label_of else self.label
