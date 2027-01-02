"""Every live event a chat turn or a plan run can emit. Shown in Ask Introlee as
the answer streaming in, a tool timeline ("Searching our company data…" →
"Done, 24 companies"), sub-agent progress and approval cards. Events carry
labels and summaries only: never a key, a raw error message or private facts."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, TypeAdapter


def _now() -> datetime:
    return datetime.now(UTC)


class _Event(BaseModel):
    seq: int | None = None
    at: datetime = Field(default_factory=_now)


class TurnStarted(_Event):
    type: Literal["turn.started"] = "turn.started"
    turn_id: str


class MessageDelta(_Event):
    type: Literal["message.delta"] = "message.delta"
    text: str


class ToolStarted(_Event):
    type: Literal["tool.started"] = "tool.started"
    tool: str
    label: str
    args_summary: str


class ToolProgress(_Event):
    """A step inside a long tool call, e.g. "Reading their team page"."""

    type: Literal["tool.progress"] = "tool.progress"
    tool: str
    label: str
    detail: str


class ToolCompleted(_Event):
    type: Literal["tool.completed"] = "tool.completed"
    tool: str
    label: str
    summary: str
    sources: int = 0
    duration_ms: int


class ToolFailed(_Event):
    type: Literal["tool.failed"] = "tool.failed"
    tool: str
    label: str
    reason: str
    duration_ms: int


class WorkflowStarted(_Event):
    type: Literal["workflow.started"] = "workflow.started"
    plan_id: str
    goal_id: str | None = None
    summary: str


class MissionStarted(_Event):
    type: Literal["mission.started"] = "mission.started"
    mission_id: str
    agent: str
    label: str


class MissionCompleted(_Event):
    type: Literal["mission.completed"] = "mission.completed"
    mission_id: str
    agent: str
    label: str
    summary: str
    duration_ms: int


class MissionFailed(_Event):
    type: Literal["mission.failed"] = "mission.failed"
    mission_id: str
    agent: str
    label: str
    reason: str
    duration_ms: int


class ResultsFound(_Event):
    """What a research session has just found on public pages, each with its quote and page,
    so a person sees it while the session goes on."""

    type: Literal["results.found"] = "results.found"
    mission_id: str
    items: list[dict[str, Any]]


class BlockEvent(_Event):
    """One AskBlock the web already renders: text, items, plan or approval."""

    type: Literal["block"] = "block"
    block: dict[str, Any]


class ApprovalRequired(_Event):
    type: Literal["approval.required"] = "approval.required"
    approval_id: str
    block: dict[str, Any]


class MemoryProposed(_Event):
    type: Literal["memory.proposed"] = "memory.proposed"
    fact_id: str
    section: str
    key: str
    value: Any
    source: str


class TurnCompleted(_Event):
    type: Literal["turn.completed"] = "turn.completed"
    usage: dict[str, Any]


class PlanReady(_Event):
    """The plan before it runs: who wrote it and each mission, with the
    missions whose results it works from (`after`)."""

    type: Literal["plan.ready"] = "plan.ready"
    plan_id: str
    planned_by: str
    rationale: str
    missions: list[dict[str, Any]]


class PlanFinished(_Event):
    type: Literal["plan.finished"] = "plan.finished"
    plan_id: str
    status: str
    # What the plan actually did, in a sentence.
    summary: str = ""


class ErrorEvent(_Event):
    type: Literal["error"] = "error"
    code: str


Event = Annotated[
    TurnStarted
    | MessageDelta
    | ToolStarted
    | ToolProgress
    | ToolCompleted
    | ToolFailed
    | WorkflowStarted
    | MissionStarted
    | MissionCompleted
    | MissionFailed
    | ResultsFound
    | BlockEvent
    | ApprovalRequired
    | MemoryProposed
    | TurnCompleted
    | PlanReady
    | PlanFinished
    | ErrorEvent,
    Field(discriminator="type"),
]
EventAdapter: TypeAdapter[Event] = TypeAdapter(Event)

TERMINAL = frozenset({"turn.completed", "plan.finished", "error"})
