from __future__ import annotations

import uuid
from datetime import datetime
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, Field, SecretStr, model_validator


class ModelTotals(BaseModel):
    provider: str | None
    model: str | None
    calls: int
    failed_calls: int
    input_tokens: int
    output_tokens: int
    cost_usd: Decimal | None


class RunSummary(BaseModel):
    id: uuid.UUID
    kind: str
    status: str
    error: str | None
    journey: str | None
    thread_kind: str | None
    thread_id: str | None
    plan_id: uuid.UUID | None
    turn_id: str | None
    user_id: uuid.UUID | None
    user_name: str | None
    user_email: str | None
    started_at: datetime
    ended_at: datetime | None
    latency_ms: int | None
    calls: int
    failed_calls: int
    input_tokens: int
    output_tokens: int
    cost_usd: Decimal | None
    models: list[ModelTotals]
    failed_children: int


class RunPage(BaseModel):
    items: list[RunSummary]
    next_cursor: str | None


class CallSummary(BaseModel):
    id: uuid.UUID
    created_at: datetime
    step_id: uuid.UUID | None
    agent: str | None
    role: str | None
    provider: str | None
    model: str | None
    key_source: str | None
    prompt_name: str | None
    prompt_version: str | None
    input_tokens: int | None
    output_tokens: int | None
    cached_tokens: int | None
    reasoning_tokens: int | None
    tokens_estimated: bool
    cost_usd: Decimal | None
    latency_ms: int | None
    ttft_ms: int | None
    status: str
    error_class: str | None


class StepNode(BaseModel):
    id: uuid.UUID
    parent_id: uuid.UUID | None
    kind: str
    name: str
    status: str
    error: str | None
    mission_id: str | None
    approval_id: str | None
    started_at: datetime
    ended_at: datetime | None
    latency_ms: int | None
    input: Any
    output: Any
    meta: dict[str, Any] | None
    # Plain words for a data call, e.g. "Read companies" and "12 results"; empty otherwise.
    label: str | None = None
    summary: str | None = None
    calls: list[CallSummary]
    children: list[StepNode]


class RunTree(BaseModel):
    run: RunSummary
    input: Any
    output: Any
    calls: list[CallSummary]
    steps: list[StepNode]


class CallDetail(CallSummary):
    job_id: uuid.UUID | None
    mission_id: str | None
    user_id: uuid.UUID | None
    user_name: str | None
    user_email: str | None
    journey: str | None
    thread_kind: str | None
    thread_id: str | None
    plan_id: uuid.UUID | None
    turn_id: str | None
    input: Any
    output: Any
    tools: Any


class FailedCall(CallSummary):
    job_id: uuid.UUID | None
    user_id: uuid.UUID | None
    user_name: str | None
    user_email: str | None
    journey: str | None


class FailurePage(BaseModel):
    items: list[FailedCall]
    next_cursor: str | None


class UsageRow(BaseModel):
    key: str | None
    calls: int
    failed_calls: int
    input_tokens: int
    output_tokens: int
    cost_usd: Decimal | None
    avg_latency_ms: int | None = None
    slowest_latency_ms: int | None = None


class Usage(BaseModel):
    group_by: str
    rows: list[UsageRow]


class UserUsage(BaseModel):
    user_id: uuid.UUID
    user_name: str | None
    user_email: str | None
    totals: list[UsageRow]
    runs: RunPage


class Person(BaseModel):
    user_id: uuid.UUID
    user_name: str | None
    user_email: str | None
    goals: int
    threads: int
    runs: int
    failed_runs: int
    last_at: datetime


class PeoplePage(BaseModel):
    items: list[Person]


class GoalSummary(BaseModel):
    """One goal of a person; goal_id is empty for work tied to no goal."""

    goal_id: uuid.UUID | None
    title: str | None
    journey: str | None
    threads: int
    turns: int
    failed_turns: int
    started_at: datetime
    last_at: datetime


class PersonGoals(BaseModel):
    user_id: uuid.UUID
    user_name: str | None
    user_email: str | None
    goals: list[GoalSummary]


class ThreadSummary(BaseModel):
    """A chat, a goal run or another piece of work, with a readable title.
    parent_thread_id points to the chat that started it, if one did."""

    thread_id: str
    thread_kind: str | None
    title: str
    goal_id: uuid.UUID | None
    goal_title: str | None
    parent_thread_id: str | None
    turns: int
    failed_turns: int
    last_status: str
    started_at: datetime
    last_at: datetime


class ThreadList(BaseModel):
    items: list[ThreadSummary]


class StepBrief(BaseModel):
    name: str
    kind: str
    status: str
    error: str | None
    latency_ms: int | None
    # Data calls only: what was sent and what came back (secrets hidden), in plain words.
    input: Any = None
    output: Any = None
    label: str | None = None
    summary: str | None = None


class TurnRun(BaseModel):
    """One job inside a turn: the turn itself, its approval or its summary."""

    job_id: uuid.UUID
    kind: str
    status: str
    error: str | None
    started_at: datetime
    latency_ms: int | None
    agents: list[StepBrief]
    calls: list[CallSummary]


class Turn(BaseModel):
    key: str
    started_at: datetime
    status: str
    error: str | None
    latency_ms: int | None
    asked: str | None
    answer: str | None
    runs: list[TurnRun]


class ThreadDetail(BaseModel):
    user_id: uuid.UUID
    user_name: str | None
    user_email: str | None
    thread: ThreadSummary
    parent: ThreadSummary | None
    children: list[ThreadSummary]
    turns: list[Turn]


class EvalRunSummary(BaseModel):
    id: uuid.UUID
    kind: str
    label: str | None
    provider: str | None
    model: str | None
    status: str
    started_at: datetime
    ended_at: datetime | None
    cases: int
    passed: int
    failed: int
    pass_rate: float | None
    avg_latency_ms: int | None
    slowest_latency_ms: int | None
    # Only for runs scored by a judge model; `model` above is the model it scored.
    judge_provider: str | None = None
    judge_model: str | None = None
    not_scored: int = 0
    judge_tokens: int | None = None
    # Runs of several judges that were started together.
    batch_id: uuid.UUID | None = None


class EvalRunPage(BaseModel):
    items: list[EvalRunSummary]
    next_cursor: str | None
    kinds: list[str]


class EvalCase(BaseModel):
    case: str
    passed: bool
    score: Decimal | None
    reason: str | None
    latency_ms: int | None
    expected: Any = None
    got: Any = None
    user_id: uuid.UUID | None
    thread_id: str | None
    job_id: uuid.UUID | None


class EvalRunDetail(BaseModel):
    run: EvalRunSummary
    cases: list[EvalCase]


class EvalCaseChange(BaseModel):
    case: str
    change: str
    base: EvalCase | None
    target: EvalCase | None


class EvalComparison(BaseModel):
    base: EvalRunSummary
    target: EvalRunSummary
    worse: int
    better: int
    same: int
    new: int
    missing: int
    cases: list[EvalCaseChange]


class EvalTrendPoint(BaseModel):
    id: uuid.UUID
    kind: str
    model: str | None
    started_at: datetime
    cases: int
    passed: int
    pass_rate: float | None
    avg_latency_ms: int | None


class EvalTrend(BaseModel):
    points: list[EvalTrendPoint]


# --- starting the judge from the admin console ---

JudgeProvider = Literal["openai", "anthropic", "gemini", "qwen"]


class JudgeProviderInfo(BaseModel):
    id: JudgeProvider
    label: str
    # Whether this service has a key of its own for it. Never the key.
    saved_key: bool
    default_model: str | None


class JudgeSetup(BaseModel):
    available: bool
    reason: Literal["production", "recording_off"] | None
    providers: list[JudgeProviderInfo]
    running_batch: uuid.UUID | None


class JudgeModelsRequest(BaseModel):
    provider: JudgeProvider
    api_key: SecretStr | None = Field(default=None, max_length=400)


class JudgeModels(BaseModel):
    models: list[str]


class JudgePick(JudgeModelsRequest):
    model: str = Field(min_length=1, max_length=120, pattern=r"^[A-Za-z0-9._:/-]+$")


class JudgeStart(BaseModel):
    judges: list[JudgePick] = Field(min_length=1, max_length=4)
    limit: int = Field(default=10, ge=1, le=50)
    days: int = Field(default=30, ge=1, le=90)

    @model_validator(mode="after")
    def _each_judge_once(self) -> JudgeStart:
        if len({(j.provider, j.model) for j in self.judges}) < len(self.judges):
            raise ValueError("each model can be chosen once")
        return self


class JudgeStarted(BaseModel):
    batch_id: uuid.UUID


class JudgeProgress(BaseModel):
    provider: JudgeProvider
    model: str
    status: Literal["waiting", "running", "done", "failed"] = "waiting"
    scored: int = 0
    not_scored: int = 0
    passed: int = 0
    error: str | None = None
    run_id: uuid.UUID | None = None


class JudgeBatch(BaseModel):
    id: uuid.UUID
    status: Literal["running", "done", "failed"] = "running"
    error: str | None = None
    limit: int
    days: int
    started_at: datetime
    ended_at: datetime | None = None
    # None until the turns have been read.
    turns: int | None = None
    left_out: int = 0
    judges: list[JudgeProgress]
