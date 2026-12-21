"""Ask Inroad's reach-out flow, Boardy-style: research one company with its
steps streamed live, say who to contact and why from what was found, write the
message, and keep it in Review only once the person approves. Never sends."""

from __future__ import annotations

import uuid
from typing import Any

from app.agents.concierge import tools as concierge_tools
from app.agents.concierge.tools import TurnDeps, build_tools
from app.agents.outreach_writer.agent import Written
from app.connectors.inroad_api.tools import DraftRefused, NotSupported, SendRefused
from app.context.builder import ContextPack
from app.conversations import approvals
from app.streaming.emitter import Emitter
from tests.runtime.fakes import FakeApi, FakeSourcing

PERSON = str(uuid.uuid4())


class _Api(FakeApi):
    def __init__(self) -> None:
        super().__init__(uuid.uuid4())
        self.research_reads = 0
        self.saved_drafts: list[dict[str, Any]] = []
        self.sent: list[dict[str, Any]] = []
        self.refuse: str | None = None

    async def company_brief(self, user_id, goal_id, domain):
        done = self.research_reads >= 2
        return {
            "domain": domain,
            "researched": done,
            "name": "4impact capital",
            "profile": {"what_it_does": "Impact venture capital"} if done else {},
            "facts": [
                {"kind": "focus", "text": "Invests in impact tech", "source": "https://4impact.vc"}
            ]
            if done
            else [],
            "news": [],
            "people": [
                {
                    "id": PERSON,
                    "name": "Eva Example",
                    "title": "Partner",
                    "role": "executive",
                    "pick_rank": 1,
                    "why": "Leads early-stage deals",
                    "has_email": True,
                }
            ]
            if done
            else [],
        }

    async def start_company_research(self, user_id, goal_id, domain):
        return {"domain": domain, "created": True}

    async def company_research_progress(self, user_id, goal_id, domain):
        self.research_reads += 1
        events = [{"type": "phase", "phase": "gathering"}]
        if self.research_reads >= 2:
            events.append({"type": "step", "step": "people", "status": "done", "count": 3})
        return {
            "domain": domain,
            "status": "complete" if self.research_reads >= 2 else "running",
            "events": events,
        }

    async def save_person_draft(self, user_id, goal_id, person_id, subject, body):
        self.saved_drafts.append({"person": person_id, "subject": subject})

    async def send_message(self, user_id, goal_id, person_id, *, sequence_index, subject, body):
        if self.refuse:
            raise SendRefused(self.refuse)
        self.sent.append({"person": person_id, "seq": sequence_index, "body": body})
        return {"message_id": "m1", "thread_id": "t1"}


class _Tools:
    def __init__(self) -> None:
        self.sourcing = FakeSourcing()
        self.api = _Api()
        self.keys = None


def _deps(db, redis, log, key: str, tools: _Tools) -> TurnDeps:
    user = uuid.uuid4()
    goal = {
        "id": str(tools.api.goal_id),
        "journey": "founder",
        "title": "Investors for WAIVS",
        "status": "active",
    }
    pack = ContextPack(user_id=user, profile={}, goals=[goal], saved_domains=frozenset())
    return TurnDeps(
        user_id=user,
        db=db,
        redis=redis,
        tools=tools,  # type: ignore[arg-type]
        pack=pack,
        emitter=Emitter(log, key),
    )


async def test_researching_a_company_streams_its_steps_and_returns_what_was_found(
    db_session, redis, log, monkeypatch
):
    monkeypatch.setattr(concierge_tools, "RESEARCH_POLL_SECONDS", 0)
    tools = _Tools()
    research = next(
        t
        for t in build_tools(_deps(db_session, redis, log, "turn:r1", tools))
        if t.name == "research_company"
    )

    out = await research.ainvoke({"domain": "4impact.vc"})

    events = await log.read_after("turn:r1", 0)
    progress = [e.detail for e in events if e.type == "tool.progress"]
    assert "Reading their website" in progress and "People: 3 found" in progress
    assert len(progress) == len(set(progress))  # repeated events show once
    assert events[-1].type == "tool.completed"
    assert "Eva Example" in out and "Leads early-stage deals" in out


async def _written(db_session, redis, log, monkeypatch, key: str):
    async def write(api, choose, user_id, goal_id, person_id, **kwargs):
        assert person_id == PERSON and kwargs["hold"] is True
        return Written("WAIVS and impact tech", "Hi Eva, ...", "held")

    monkeypatch.setattr(concierge_tools.outreach_writer, "write", write)
    tools = _Tools()
    tools.api.research_reads = 2
    deps = _deps(db_session, redis, log, key, tools)
    writer = next(t for t in build_tools(deps) if t.name == "write_message")
    await writer.ainvoke(
        {"domain": "4impact.vc", "person_id": PERSON, "angle": "raising a seed round"}
    )
    events = await log.read_after(key, 0)
    (draft,) = [e.block for e in events if e.type == "block" and e.block["kind"] == "draft"]
    assert draft["subject"] == "WAIVS and impact tech" and draft["personName"] == "Eva Example"
    (card,) = [e for e in events if e.type == "approval.required"]
    assert card.block["action"] == "send_message"
    assert tools.api.sent == [] and tools.api.saved_drafts == []  # nothing before approval
    taken = await approvals.take(redis, user_id=deps.user_id, approval_id=card.approval_id)
    return tools, deps, taken


async def _decide(db_session, log, tools, deps, taken, approve: bool) -> str:
    from app.conversations.service import _carry_out

    return await _carry_out(
        db_session,
        None,
        Emitter(log, "turn:w2"),
        tools,
        deps.user_id,
        taken["kind"],
        taken["payload"],
        approve,
    )


async def test_approving_a_written_message_sends_exactly_that_text(
    db_session, redis, log, monkeypatch
):
    tools, deps, taken = await _written(db_session, redis, log, monkeypatch, "turn:w1")

    note = await _decide(db_session, log, tools, deps, taken, True)

    assert tools.api.sent == [{"person": PERSON, "seq": 0, "body": "Hi Eva, ..."}]
    assert "Sent" in note and "follow-up" in note


async def test_not_now_keeps_the_message_in_review_unsent(db_session, redis, log, monkeypatch):
    tools, deps, taken = await _written(db_session, redis, log, monkeypatch, "turn:w3")

    note = await _decide(db_session, log, tools, deps, taken, False)

    assert tools.api.sent == []
    assert tools.api.saved_drafts == [{"person": PERSON, "subject": "WAIVS and impact tech"}]
    assert "Review" in note and "Nothing was sent" in note


async def test_a_refused_send_says_why(db_session, redis, log, monkeypatch):
    tools, deps, taken = await _written(db_session, redis, log, monkeypatch, "turn:w4")
    tools.api.refuse = "gmail_not_connected"

    note = await _decide(db_session, log, tools, deps, taken, True)

    assert tools.api.sent == [] and "Gmail" in note and "Not sent" in note


async def test_the_goal_the_person_is_viewing_beats_their_top_priority_goal(db_session, redis, log):
    """A message written while looking at the job search must be drafted for that goal,
    not the founder goal that ranks first."""
    seen: dict[str, Any] = {}

    async def start(user_id, goal_id, person_id, *, angle=""):
        seen["goal"] = str(goal_id)
        return {"id": "run-1"}

    async def run(user_id, goal_id, person_id, run_id):
        draft = {"channel": "email", "subject": "s", "body": "b"}
        return {"status": "completed", "drafts": [draft]}

    tools = _Tools()
    tools.api.research_reads = 2

    async def brief(*args, **kwargs):
        raise NotSupported("brief")  # an inroad-api without the writer's routes

    tools.api.outreach_brief = brief  # type: ignore[attr-defined]
    tools.api.start_outreach_draft = start  # type: ignore[attr-defined]
    tools.api.outreach_draft_run = run  # type: ignore[attr-defined]
    deps = _deps(db_session, redis, log, "turn:f1", tools)
    job = {
        "id": str(uuid.uuid4()),
        "journey": "job_seeker",
        "title": "Software Engineer",
        "status": "active",
    }
    deps.pack.goals.append(job)
    deps.focus_goal_id = job["id"]
    writer = next(t for t in build_tools(deps) if t.name == "write_message")

    await writer.ainvoke({"domain": "4impact.vc", "person_id": PERSON})

    assert seen["goal"] == job["id"]


def test_the_prompt_names_the_goal_the_person_is_viewing():
    from app.conversations.service import _system_prompt

    goal = {"id": "g-1", "journey": "job_seeker", "title": "Software Engineer", "status": "active"}
    pack = ContextPack(user_id=uuid.uuid4(), profile={}, goals=[goal], saved_domains=frozenset())
    text = _system_prompt(pack, [], None, focus_goal_id="g-1")
    assert "looking at: Software Engineer" in text


async def test_a_message_the_checker_keeps_refusing_shows_no_card(
    db_session, redis, log, monkeypatch
):
    async def refuse(*args, **kwargs):
        raise DraftRefused("draft_not_usable", "We could not write a message that sticks.")

    monkeypatch.setattr(concierge_tools.outreach_writer, "write", refuse)
    tools = _Tools()
    tools.api.research_reads = 2
    deps = _deps(db_session, redis, log, "turn:refused", tools)
    writer = next(t for t in build_tools(deps) if t.name == "write_message")

    out = await writer.ainvoke({"domain": "4impact.vc", "person_id": PERSON})

    assert "could not write a message" in out
    events = await log.read_after("turn:refused", 0)
    assert not [e for e in events if e.type == "approval.required"]
