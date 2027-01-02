"""Saves one eval run and its cases to LangSmith (the project "<LANGSMITH_PROJECT>-evals"),
where the admin console's Evals tab reads them. The run also names the people and jobs it
made, so the other admin views leave them out.

Each case is a trace of its own, so deleting a person deletes the scores of their chats
and nobody else's. Every request is checked: a run that LangSmith did not take fails here,
and the run itself is sent last, so one never shows without its cases.
"""

from __future__ import annotations

import json
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from langsmith import Client

from app.observability.config import config
from app.observability.langsmith_write import active, client

AT_ONCE = 50
FEEDBACK_AT_ONCE = 4


@dataclass
class Case:
    name: str
    passed: bool
    reason: str | None = None
    score: float | None = None
    latency_ms: int | None = None
    expected: Any = None
    got: Any = None
    user_id: uuid.UUID | str | None = None
    thread_id: str | None = None
    job_ids: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Target:
    client: Client
    project: str


class ScoresNotKept(RuntimeError):
    """LangSmith is off here, so there is nowhere to keep scores."""


def target() -> Target:
    """Where scores go. Ask for it first: a run that cannot be saved should cost nothing."""
    if not active():
        raise ScoresNotKept("eval scores are kept in LangSmith, which is off here: use --no-save")
    return Target(client(), config.langsmith_evals_project)


def _plain(value: Any) -> Any:
    return json.loads(json.dumps(value, default=str))


def _run(
    project: str,
    name: str,
    started_at: datetime,
    ended_at: datetime,
    metadata: dict[str, Any],
    inputs: dict[str, Any],
    outputs: dict[str, Any],
) -> dict[str, Any]:
    run_id = str(uuid.uuid4())
    body: dict[str, Any] = _plain(
        {
            "id": run_id,
            "trace_id": run_id,
            "dotted_order": started_at.astimezone(UTC).strftime("%Y%m%dT%H%M%S%fZ") + run_id,
            "name": name,
            "run_type": "chain",
            "session_name": project,
            "start_time": started_at.astimezone(UTC).isoformat(),
            "end_time": ended_at.astimezone(UTC).isoformat(),
            "inputs": inputs,
            "outputs": outputs,
            "tags": [metadata["kind"]],
            "extra": {"metadata": {k: v for k, v in metadata.items() if v is not None}},
        }
    )
    return body


def save_run(
    *,
    kind: str,
    cases: list[Case],
    started_at: datetime,
    label: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    meta: dict[str, Any] | None = None,
    status: str = "done",
    mark: bool = True,
    to: Target | None = None,
) -> uuid.UUID:
    """`mark=False` is for a run that scored real people's threads: marking them as
    eval data would hide them from every other admin view."""
    to = to or target()
    now = datetime.now(UTC)
    latencies = [c.latency_ms for c in cases if c.latency_ms is not None]
    passed = sum(c.passed for c in cases)
    run = _run(
        to.project,
        label or kind,
        started_at,
        now,
        {
            "kind": "eval_run",
            "eval_kind": kind,
            "label": label,
            "scored_provider": provider,
            "scored_model": model,
            "status": status,
            "cases": len(cases),
            "passed": passed,
            "failed": len(cases) - passed,
            "avg_latency_ms": round(sum(latencies) / len(latencies)) if latencies else None,
            "slowest_latency_ms": max(latencies, default=None),
            "meta": meta,
            "made_users": sorted({str(c.user_id) for c in cases if c.user_id}) if mark else [],
            "made_jobs": sorted({j for c in cases for j in c.job_ids}) if mark else [],
        },
        inputs={"kind": kind},
        outputs={"passed": passed, "cases": len(cases)},
    )
    sent = [
        _run(
            to.project,
            c.name,
            started_at,
            now,
            {
                "kind": "eval_case",
                "eval_run_id": run["id"],
                "eval_kind": kind,
                "case": c.name,
                "passed": c.passed,
                "score": None if c.score is None else str(c.score),
                "latency_ms": c.latency_ms,
                "user_id": str(c.user_id) if c.user_id else None,
                "thread_id": c.thread_id,
                "job_ids": c.job_ids,
            },
            inputs={"expected": c.expected},
            outputs={"got": c.got, "reason": c.reason},
        )
        for c in cases
    ]
    for i in range(0, len(sent), AT_ONCE):
        _send(to.client, sent[i : i + AT_ONCE])
    _send(to.client, [run])
    _keep(to, [*sent, run])
    if not mark:
        _score_jobs(to, kind, cases)
    return uuid.UUID(run["id"])


def _keep(to: Target, runs: list[dict[str, Any]]) -> None:
    """LangSmith deletes a trace after 14 days unless it has feedback, then after 180. The
    pass rate over time needs the longer one."""
    project = to.client.read_project(project_name=to.project)
    with ThreadPoolExecutor(FEEDBACK_AT_ONCE) as pool:
        for done in [
            pool.submit(
                to.client.create_feedback,
                run["id"],
                "passed",
                score=run["extra"]["metadata"]["passed"],
                session_id=project.id,
                start_time=datetime.fromisoformat(run["start_time"]),
            )
            for run in runs
        ]:
            done.result()


def _score_jobs(to: Target, kind: str, cases: list[Case]) -> None:
    """The score on the judged work itself, to find good and bad ones in LangSmith. This
    does not make LangSmith keep the person's chat for longer."""
    project = to.client.read_project(project_name=config.langsmith_project)
    for case in cases:
        for job_id in case.job_ids:
            to.client.create_feedback(
                job_id,
                kind,
                score=case.score if case.score is not None else float(case.passed),
                comment=case.reason,
                session_id=project.id,
                extend_trace_retention=False,
            )


def _send(client: Client, runs: list[dict[str, Any]]) -> None:
    client.request_with_retries("POST", "/runs/batch", json={"post": runs, "patch": []})
