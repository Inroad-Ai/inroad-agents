"""The person view: a person, their goals, each goal's threads (chats and goal
runs), and each thread's turns. Threads and goals are built from the job rows
here, so every view counts them the same way. Ids stay internal; titles come
from what the person asked or the goal's own title."""

from __future__ import annotations

import asyncio
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from app.observability import content, redact, repository
from app.observability.repository import Row
from app.observability.schemas import (
    CallSummary,
    GoalSummary,
    PeoplePage,
    Person,
    PersonGoals,
    StepBrief,
    ThreadDetail,
    ThreadList,
    ThreadSummary,
    Turn,
    TurnRun,
)

# Enough for a person's recent history; older work is still in the run list.
USER_JOB_LIMIT = 3000
THREAD_JOB_LIMIT = 150
_TITLE_LENGTH = 90
# Jobs that come with a turn but are not one.
_FOLLOWERS = {"chat_summary", "approval_decided"}
_KIND_TITLES = {
    "chat": "Chat",
    "plan": "Goal run",
    "resume_tailor": "Resume tailoring",
    "outreach_draft": "Outreach draft",
    "industry_map": "Industry map",
    "founder_brief": "Founder brief",
    "project": "Project",
    "recommend": "Journey suggestion",
    "intake": "Onboarding",
    "files": "Picture reading",
}


def thread_key(thread_id: str | None, job_id: uuid.UUID) -> str:
    return thread_id or f"job:{job_id}"


def _turn_key(job: Any) -> str:
    return str(job.turn_id) if job.turn_id else str(job.id)


def _turns(jobs: list[Any]) -> dict[str, list[Any]]:
    """The thread's jobs, oldest first, by turn. A summary or a pressed approval is not
    something the person asked, so without a turn of its own it joins the one before it."""
    asked = {_turn_key(j) for j in jobs if j.name not in _FOLLOWERS}
    grouped: dict[str, list[Any]] = {}
    last: str | None = None
    for job in jobs:
        key = _turn_key(job)
        if key not in asked and last is not None:
            key = last
        grouped.setdefault(key, []).append(job)
        last = key
    return grouped


def said(value: Any) -> str | None:
    """Readable text from a saved job input or output; None for a bare status."""
    if isinstance(value, str):
        text = value.strip()
        return text if " " in text else None
    if isinstance(value, dict):
        for key in ("text", "request", "message", "answer", "summary", "outcome"):
            found = value.get(key)
            if isinstance(found, str) and found.strip():
                return found.strip()
    return None


def _short(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _TITLE_LENGTH else text[: _TITLE_LENGTH - 1].rstrip() + "…"


@dataclass
class _Thread:
    key: str
    jobs: list[Any] = field(default_factory=list)  # newest first
    goal_id: uuid.UUID | None = None
    parent: str | None = None


def _title(thread: _Thread, kind: str | None, goal_title: str | None) -> str:
    for job in reversed(thread.jobs):  # oldest first: the first thing asked
        if job.name in ("chat_turn", "goal_run") and (text := said(job.input)):
            return _short(text)
    label = _KIND_TITLES.get(kind or "", (kind or "work").replace("_", " ").capitalize())
    return f"{label}: {goal_title}" if goal_title else label


def build_threads(rows: list[Any]) -> list[ThreadSummary]:
    """Rows newest first, as user_jobs returns them; threads newest first."""
    threads: dict[str, _Thread] = {}
    titles: dict[uuid.UUID, str] = {}
    for row in rows:
        key = thread_key(row.thread_id, row.id)
        thread = threads.setdefault(key, _Thread(key))
        thread.jobs.append(row)
        thread.goal_id = thread.goal_id or row.goal_id
        thread.parent = thread.parent or row.parent_thread_id
        if row.goal_id and row.goal_title and row.goal_id not in titles:
            titles[row.goal_id] = row.goal_title
    # A chat tied to no goal belongs to the goal of the run it started.
    for thread in threads.values():
        parent = threads.get(thread.parent) if thread.parent else None
        if parent is not None and parent.goal_id is None and thread.goal_id:
            parent.goal_id = thread.goal_id
    out = []
    for thread in threads.values():
        kind = next((j.thread_kind for j in thread.jobs if j.thread_kind), None)
        turns = _turns(thread.jobs[::-1])
        main = next((j for j in thread.jobs if j.name not in _FOLLOWERS), thread.jobs[0])
        goal_title = titles.get(thread.goal_id) if thread.goal_id else None
        out.append(
            ThreadSummary(
                thread_id=thread.key,
                thread_kind=kind,
                title=_title(thread, kind, goal_title),
                goal_id=thread.goal_id,
                goal_title=goal_title,
                parent_thread_id=thread.parent,
                turns=len(turns),
                failed_turns=sum(any(j.status == "failed" for j in js) for js in turns.values()),
                last_status=main.status,
                started_at=thread.jobs[-1].started_at,
                last_at=thread.jobs[0].started_at,
            )
        )
    return out


def build_goals(rows: list[Any], threads: list[ThreadSummary]) -> list[GoalSummary]:
    journeys: dict[uuid.UUID, str] = {}
    for row in rows:
        if row.goal_id and row.journey and row.goal_id not in journeys:
            journeys[row.goal_id] = row.journey
    grouped: dict[uuid.UUID | None, list[ThreadSummary]] = defaultdict(list)
    for thread in threads:
        grouped[thread.goal_id].append(thread)
    goals = [
        GoalSummary(
            goal_id=goal_id,
            title=next((t.goal_title for t in items if t.goal_title), None),
            journey=journeys.get(goal_id) if goal_id else None,
            threads=len(items),
            turns=sum(t.turns for t in items),
            failed_turns=sum(t.failed_turns for t in items),
            started_at=min(t.started_at for t in items),
            last_at=max(t.last_at for t in items),
        )
        for goal_id, items in grouped.items()
    ]
    return sorted(goals, key=lambda g: g.last_at, reverse=True)


async def people(*, limit: int, include_evals: bool = False) -> PeoplePage:
    rows = await repository.people(limit=limit, include_evals=include_evals)
    return PeoplePage(
        items=[
            Person(
                user_id=r.user_id,
                user_name=None,
                user_email=None,
                goals=r.goals,
                threads=r.threads,
                runs=r.runs,
                failed_runs=r.failed_runs,
                last_at=r.last_at,
            )
            for r in rows
        ]
    )


async def goals(user_id: uuid.UUID) -> PersonGoals:
    rows = await repository.user_jobs(user_id, USER_JOB_LIMIT)
    return PersonGoals(
        user_id=user_id,
        user_name=None,
        user_email=None,
        goals=build_goals(rows, build_threads(rows)),
    )


async def threads(user_id: uuid.UUID, *, goal_id: uuid.UUID | None, no_goal: bool) -> ThreadList:
    found = build_threads(await repository.user_jobs(user_id, USER_JOB_LIMIT))
    if goal_id is not None:
        found = [t for t in found if t.goal_id == goal_id]
    elif no_goal:
        found = [t for t in found if t.goal_id is None]
    return ThreadList(items=found)


def _main(jobs: list[Row]) -> Row:
    return next((j for j in jobs if j.name not in _FOLLOWERS), jobs[0])


async def _said(jobs: list[Row]) -> dict[uuid.UUID, tuple[str | None, str | None]]:
    """What was asked and answered in each job. A job that kept neither is read from its
    model calls."""
    found = {
        j.id: (said(j.input) or content.described_input(j.input) or None, said(j.output))
        for j in jobs
    }
    names = {j.id: j.name for j in jobs}
    unclear = [job_id for job_id, (asked, answer) in found.items() if not (asked and answer)]
    for job_id, edges in (await repository.edges_of_jobs(unclear)).items():
        if edges is not None:
            first_input, outputs = edges
            asked, answer = found[job_id]
            found[job_id] = (
                asked or content.asked_text(names[job_id], first_input) or None,
                answer or next((t for t in map(content.answer_text, outputs) if t), None),
            )
    return found


def _status(jobs: list[Row]) -> tuple[str, str | None]:
    failed = next((j for j in jobs if j.status == "failed"), None)
    if failed is not None:
        return "failed", failed.error
    if any(j.status == "running" for j in jobs):
        return "running", None
    return "done", None


async def thread_detail(user_id: uuid.UUID, key: str) -> ThreadDetail | None:
    jobs, recent = await asyncio.gather(
        repository.thread_jobs(user_id, key, THREAD_JOB_LIMIT),
        repository.user_jobs(user_id, USER_JOB_LIMIT),
    )
    if not jobs:
        return None
    summaries = build_threads(recent)
    by_key = {t.thread_id: t for t in summaries}
    # A thread older than the person's recent history is summarised from its own jobs.
    this = by_key.get(key) or build_threads(list(reversed(jobs)))[0]
    ids = [j.id for j in jobs]
    steps: dict[uuid.UUID, list[StepBrief]] = defaultdict(list)
    step_rows, call_rows = await asyncio.gather(
        repository.agent_steps(ids), repository.calls_of_jobs(ids)
    )
    for row in step_rows:
        brief = StepBrief.model_validate(row, from_attributes=True)
        if brief.kind != "data_call":
            brief.input = brief.output = None
        steps[row.job_id].append(
            brief.model_copy(update=redact.described(brief.kind, brief.name, brief.output))
        )
    calls: dict[uuid.UUID, list[CallSummary]] = defaultdict(list)
    for row in call_rows:
        calls[row.job_id].append(CallSummary.model_validate(row, from_attributes=True))
    grouped = _turns(jobs)
    said_in = await _said([_main(members) for members in grouped.values()])
    turns = []
    for turn_key, members in grouped.items():
        main = _main(members)
        asked, answer = said_in[main.id]
        status, error = _status(members)
        turns.append(
            Turn(
                key=turn_key,
                started_at=members[0].started_at,
                status=status,
                error=error,
                latency_ms=main.latency_ms,
                asked=asked,
                answer=answer,
                runs=[
                    TurnRun(
                        job_id=j.id,
                        kind=j.name,
                        status=j.status,
                        error=j.error,
                        started_at=j.started_at,
                        latency_ms=j.latency_ms,
                        agents=steps.get(j.id, []),
                        calls=calls.get(j.id, []),
                    )
                    for j in members
                ],
            )
        )
    parent = by_key.get(this.parent_thread_id) if this.parent_thread_id else None
    return ThreadDetail(
        user_id=user_id,
        user_name=None,
        user_email=None,
        thread=this,
        parent=parent,
        children=[t for t in summaries if t.parent_thread_id == key],
        turns=turns,
    )
