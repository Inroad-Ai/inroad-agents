"""Ask Inroad writes a job seeker's first message through inroad-api's own drafting, so
the evidence checks apply. Founder goals keep the agents writer. Nothing is sent."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from app.agents.concierge import drafts
from app.agents.concierge.tools import build_tools
from app.connectors.base import ConnectorUnavailable
from app.conversations import approvals
from tests.runtime.test_reach_out import PERSON, _Api, _deps, _Tools

DRAFT = {"channel": "email", "subject": "Your FastAPI backend", "body": "Hi Eva,\n\nI saw it."}


class _DraftApi(_Api):
    def __init__(self) -> None:
        super().__init__()
        self.research_reads = 2
        self.started: list[dict[str, Any]] = []
        self.statuses = ["pending", "completed"]
        self.result: dict[str, Any] = {"drafts": [DRAFT, {**DRAFT, "channel": "linkedin"}]}
        self.refuse_start = False

    async def start_outreach_draft(self, user_id, goal_id, person_id, *, angle=""):
        if self.refuse_start:
            raise ConnectorUnavailable("inroad-api answered 409", status=409)
        self.started.append({"person": person_id, "angle": angle})
        return {"id": "run-1"}

    async def outreach_draft_run(self, user_id, goal_id, person_id, run_id):
        status = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        return {"status": status, **self.result}


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(drafts, "OUTREACH_POLL_SECONDS", 0)


def _job_seeker_writer(db, redis, log, key, api):
    tools = _Tools()
    tools.api = api
    deps = _deps(db, redis, log, key, tools)
    deps.pack.goals[0]["journey"] = "job_seeker"
    writer = next(t for t in build_tools(deps) if t.name == "write_message")
    return tools, deps, writer


async def test_the_draft_comes_from_inroad_api_with_the_angle(db_session, redis, log):
    api = _DraftApi()
    tools, deps, writer = _job_seeker_writer(db_session, redis, log, "turn:a1", api)

    await writer.ainvoke({"domain": "4impact.vc", "person_id": PERSON, "angle": "a backend role"})

    assert api.started == [{"person": PERSON, "angle": "a backend role"}]
    events = await log.read_after("turn:a1", 0)
    (draft,) = [e.block for e in events if e.type == "block" and e.block["kind"] == "draft"]
    assert draft["subject"] == DRAFT["subject"] and draft["body"] == DRAFT["body"]
    (card,) = [e for e in events if e.type == "approval.required"]
    assert card.block["action"] == "send_message"
    assert api.sent == []  # nothing before the person approves
    taken = await approvals.take(redis, user_id=deps.user_id, approval_id=card.approval_id)
    assert taken["payload"]["body"] == DRAFT["body"]


async def test_a_message_inroad_api_refuses_to_write_is_reported_and_no_card_is_shown(
    db_session, redis, log
):
    api = _DraftApi()
    api.statuses = ["failed"]
    api.result = {"error_code": "draft_not_usable", "error": "x", "drafts": []}
    _, _, writer = _job_seeker_writer(db_session, redis, log, "turn:a2", api)

    out = await writer.ainvoke({"domain": "4impact.vc", "person_id": PERSON})

    assert "none was written" in out
    events = await log.read_after("turn:a2", 0)
    assert not [e for e in events if e.type == "approval.required"]
    assert not [e for e in events if e.type == "block" and e.block["kind"] == "draft"]


async def test_a_draft_that_is_too_slow_is_not_waited_for_forever(
    db_session, redis, log, monkeypatch
):
    monkeypatch.setattr(drafts, "OUTREACH_WAIT_SECONDS", 0)
    api = _DraftApi()
    api.statuses = ["running"]
    _, _, writer = _job_seeker_writer(db_session, redis, log, "turn:a3", api)

    out = await writer.ainvoke({"domain": "4impact.vc", "person_id": PERSON})

    assert "still being written" in out


async def test_a_refused_start_is_a_plain_message_not_a_crash(db_session, redis, log):
    api = _DraftApi()
    api.refuse_start = True
    _, _, writer = _job_seeker_writer(db_session, redis, log, "turn:a4", api)

    out = await writer.ainvoke({"domain": "4impact.vc", "person_id": PERSON})

    assert "could not be written" in out


async def test_a_founder_goal_still_uses_the_agents_writer(db_session, redis, log, monkeypatch):
    from app.agents.concierge import tools as concierge_tools
    from app.agents.message_writer.agent import Message

    called: list[str] = []

    async def write(choice, **kwargs):
        called.append("agents")
        return Message(subject="s", body="b")

    async def resolve(*args, **kwargs):
        return object()

    monkeypatch.setattr(concierge_tools.message_writer, "write", write)
    monkeypatch.setattr(concierge_tools, "resolve", resolve)
    api = _DraftApi()
    tools = _Tools()
    tools.api = api
    deps = _deps(db_session, redis, log, "turn:a5", tools)  # the helper's goal is a founder's
    writer = next(t for t in build_tools(deps) if t.name == "write_message")

    await writer.ainvoke({"domain": "4impact.vc", "person_id": PERSON})

    assert called == ["agents"] and api.started == []
    assert uuid.UUID(str(deps.user_id))


async def test_a_long_angle_is_clipped_to_what_inroad_api_accepts(db_session, redis, log):
    api = _DraftApi()
    _, _, writer = _job_seeker_writer(db_session, redis, log, "turn:a6", api)

    await writer.ainvoke({"domain": "4impact.vc", "person_id": PERSON, "angle": "x" * 900})

    assert len(api.started[0]["angle"]) == drafts.MAX_ANGLE_CHARS
