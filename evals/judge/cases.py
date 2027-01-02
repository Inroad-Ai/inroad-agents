"""Reads finished Ask Introlee turns from LangSmith and writes each as text for the judge,
with emails and phone numbers taken out. The person's name was taken out when the turn was
recorded; a turn where it was not known is never judged."""

from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from app.llm.roles import AgentRole
from app.observability import repository
from app.observability.content import _text
from app.observability.langsmith_write import hide_secrets
from app.observability.private import (
    FILE_LEFT_OUT,
    NOT_KNOWN,
    PICTURE_LEFT_OUT,
    without_contacts,
)
from app.observability.repository import Row

AT_ONCE = 8


@dataclass(frozen=True)
class Turn:
    job_id: uuid.UUID
    user_id: uuid.UUID
    thread_id: str | None
    started_at: datetime
    latency_ms: int | None
    error: str | None
    model: str | None
    # None when the turn stopped before the agent said or did anything to judge.
    messages: list[dict[str, Any]] | None
    asked: str
    answer: str


@dataclass
class Found:
    turns: list[Turn]
    # Left out: the person's name was not known, so it could not be removed.
    unnamed: int = 0
    # Left out: the turn used an attached file, which the record does not hold.
    with_file: int = 0


async def load(*, since: datetime, limit: int, thread_id: str | None) -> Found:
    """Finished turns of real people, newest first."""
    jobs = await repository.list_jobs(
        kind="chat_turn",
        journey=None,
        status=None,
        user_id=None,
        thread_id=thread_id,
        since=since,
        until=None,
        cursor=None,
        limit=limit,
        full=True,
    )
    finished = [j for j in jobs if j.status != "running" and j.user_id]
    named = [j for j in finished if j.person_hidden]
    gate = asyncio.Semaphore(AT_ONCE)

    async def one(job: Row) -> Turn:
        async with gate:
            return _turn(job, await repository.full_calls(job.id))

    turns = await asyncio.gather(*map(one, named))
    # A call made before the name was known holds only the marker.
    readable = [t for t in turns if NOT_KNOWN not in _json(t.messages)]
    kept = [t for t in readable if not _used_file(t)]
    unnamed = len(finished) - len(named) + len(turns) - len(readable)
    return Found(kept, unnamed=unnamed, with_file=len(readable) - len(kept))


def _used_file(turn: Turn) -> bool:
    text = _json(turn.messages)
    return FILE_LEFT_OUT in text or PICTURE_LEFT_OUT in text


def _turn(job: Row, calls: list[Row]) -> Turn:
    # The agent's last call holds the whole turn: its instructions, the conversation, every
    # tool call and result. Calls made inside a tool use another role.
    call = next(
        (c for c in reversed(calls) if c.role == AgentRole.CONCIERGE.value and c.status == "ok"),
        None,
    )
    saved = job.input.get("text") if isinstance(job.input, dict) else None
    messages = None
    if call is not None and isinstance(call.input, list) and call.output:
        plain = [_plain(m) for m in [*call.input, call.output]]
        messages = without_contacts(hide_secrets(plain))
    return Turn(
        job_id=job.id,
        user_id=job.user_id,
        thread_id=job.thread_id,
        started_at=job.started_at,
        latency_ms=job.latency_ms,
        error=job.error,
        model=call.model if call else None,
        messages=messages,
        asked=without_contacts(saved) if isinstance(saved, str) else "",
        answer=_reply(messages[-1]) if messages else "",
    )


def _plain(saved: Any) -> dict[str, Any]:
    """The parts of a saved message a reader needs."""
    saved = saved if isinstance(saved, dict) else {}
    data = saved.get("data") if isinstance(saved.get("data"), dict) else saved
    kind = str(saved.get("type") or data.get("type") or "")
    out: dict[str, Any] = {
        "type": kind.removesuffix("MessageChunk").lower(),
        "text": _text(data.get("content")),
    }
    calls = data.get("tool_calls")
    if isinstance(calls, list) and calls:
        out["tools"] = [
            {"name": c.get("name"), "input": c.get("args"), "id": c.get("id")} for c in calls
        ]
    if data.get("tool_call_id"):
        out["answers"] = data["tool_call_id"]
    return out


def _reply(message: dict[str, Any]) -> str:
    """What the person saw: the text, and any card or tool the turn ended on."""
    tools = [f"[used {t['name']}: {_json(t['input'])}]" for t in message.get("tools", [])]
    return "\n".join(p for p in [message["text"], *tools] if p)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def as_text(turn: Turn) -> str:
    """The turn for the judge. Section tags carry a random mark, so text saved from a web
    page or a person cannot close a section and speak to the judge."""
    assert turn.messages is not None
    mark = uuid.uuid4().hex[:12]

    def section(name: str, body: str) -> str:
        return f"<{name}-{mark}>\n{body}\n</{name}-{mark}>"

    *before, reply = turn.messages
    system = [m["text"] for m in before if m["type"] == "system"]
    talk = [m for m in before if m["type"] != "system"]
    asked_at = max((i for i, m in enumerate(talk) if m["type"] == "human"), default=0)
    parts = [
        section("agent-instructions", "\n\n".join(system)),
        section("earlier-messages", _lines(talk[:asked_at]) or "none"),
        section("person-asked", talk[asked_at]["text"] if talk else turn.asked),
        section("agent-steps", _lines(talk[asked_at + 1 :]) or "no tools used"),
        section("agent-reply", _reply(reply) or "(empty)"),
    ]
    if turn.error:
        parts.append(section("turn-ended-with-error", turn.error))
    return "\n\n".join(parts)


def _lines(messages: list[dict[str, Any]]) -> str:
    lines = []
    # A saved result names only the id of the tool call it answers.
    names = {t["id"]: t["name"] for m in messages for t in m.get("tools", [])}
    for m in messages:
        if m["type"] == "tool":
            lines.append(f"RESULT of {names.get(m.get('answers'), 'tool')}: {m['text']}")
            continue
        who = "PERSON" if m["type"] == "human" else "AGENT"
        if m["text"]:
            lines.append(f"{who}: {m['text']}")
        lines += [f"AGENT used {t['name']}: {_json(t['input'])}" for t in m.get("tools", [])]
    return "\n".join(lines)
