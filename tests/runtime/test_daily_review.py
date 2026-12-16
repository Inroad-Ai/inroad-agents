"""The daily review, Boardy-style: for each active goal, most important
first, look for new matches when the last search is a week old, and ask for
the day's drafts (more for the top goal). Each goal leaves an episode, so Ask
Inroad can say what was done. Nothing is sent."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from app.memory import repository as memory_repository
from app.reviews import service
from app.runs import repository as runs_repository
from tests.runtime.fakes import FakeApi


class _Arq:
    def __init__(self) -> None:
        self.jobs: list[tuple[Any, ...]] = []
        self.job_ids: list[str | None] = []
        self.defers: list[Any] = []

    async def enqueue_job(self, name: str, *args: Any, **kwargs: Any) -> None:
        self.jobs.append((name, *args))
        self.job_ids.append(kwargs.get("_job_id"))
        self.defers.append(kwargs.get("_defer_by"))


class _Api(FakeApi):
    def __init__(self, goals: list[dict[str, Any]]) -> None:
        super().__init__(uuid.uuid4())
        self.goals = goals
        self.draft_calls: list[tuple[str, int]] = []
        self.quiet: list[dict[str, Any]] = []
        self.fresh: list[dict[str, Any]] = []
        self.saved: list[dict[str, Any]] = []

    async def fresh_contacts(self, user_id: uuid.UUID, goal_id: Any, limit: int) -> list[Any]:
        return self.fresh[:limit]

    async def quiet_threads(self, user_id: uuid.UUID, goal_id: Any, days: int) -> list[Any]:
        return self.quiet

    async def company_brief(self, user_id: uuid.UUID, goal_id: Any, domain: str) -> Any:
        return {"domain": domain, "name": "Acme", "facts": [], "news": [], "people": []}

    async def context(self, user_id: uuid.UUID) -> dict[str, Any]:
        return {"profile": {}, "goals": self.goals, "saved_companies": self.saved}

    async def draft_today(self, user_id: uuid.UUID, goal_id: Any, limit: int) -> list[Any]:
        self.draft_calls.append((str(goal_id), limit))
        return [{"domain": "acme.example", "kind": "reach_out", "sequence_index": 0}][:limit]


def _goal(title: str, priority: int, status: str = "active") -> dict[str, Any]:
    return {
        "id": str(uuid.uuid4()),
        "journey": "job_seeker",
        "title": title,
        "status": status,
        "priority": priority,
    }


async def test_each_active_goal_gets_drafts_by_priority_and_a_search_when_stale(db_session):
    user = uuid.uuid4()
    top, second, paused = _goal("Backend job", 1), _goal("Customers", 2), _goal("Old", 3, "paused")
    api = _Api([second, paused, top])
    arq = _Arq()
    await runs_repository.create_plan(
        db_session,
        user_id=user,
        goal_id=uuid.UUID(second["id"]),
        api_run_id=None,
        trigger="ask_inroad",
        goal_intent_version=None,
    )
    await db_session.commit()

    await service.review(db_session, arq, api, user_id=user, capability="cap")

    assert api.draft_calls == [(top["id"], 3), (second["id"], 1)]
    assert [job[0] for job in arq.jobs] == ["run_plan_job"]  # only the goal never searched
    episodes = await memory_repository.recent_episodes(db_session, user_id=user)
    texts = " ".join(e.summary for e in episodes)
    assert "Backend job" in texts and "acme.example" in texts and "Review" in texts
    assert "Old" not in texts


async def test_a_week_old_search_runs_again(db_session):
    user = uuid.uuid4()
    goal = _goal("Backend job", 1)
    api, arq = _Api([goal]), _Arq()
    plan = await runs_repository.create_plan(
        db_session,
        user_id=user,
        goal_id=uuid.UUID(goal["id"]),
        api_run_id=None,
        trigger="ask_inroad",
        goal_intent_version=None,
    )
    plan.created_at = datetime.now(UTC) - timedelta(days=8)
    await db_session.commit()

    await service.review(db_session, arq, api, user_id=user, capability="cap")

    assert len(arq.jobs) == 1


async def test_the_route_queues_one_review_per_person_per_day(api_client):
    from app.main import app

    arq = _Arq()
    app.state.arq = arq
    user = str(uuid.uuid4())
    response = await api_client.post("/v1/reviews", json={"user_id": user, "capability": "c"})
    assert response.status_code == 202
    assert arq.jobs == [("daily_review_job", user, "c")]
    assert arq.job_ids[0] == f"review:{user}:{datetime.now(UTC).date().isoformat()}"
    assert arq.defers == [None]  # no delay asked: it starts now


async def test_the_route_can_start_a_review_later_to_spread_the_load(api_client):
    from datetime import timedelta

    from app.main import app

    arq = _Arq()
    app.state.arq = arq
    user = str(uuid.uuid4())
    body = {"user_id": user, "capability": "c", "delay_seconds": 900}
    assert (await api_client.post("/v1/reviews", json=body)).status_code == 202
    assert arq.defers == [timedelta(seconds=900)]
    too_long = {**body, "delay_seconds": 86400}
    assert (await api_client.post("/v1/reviews", json=too_long)).status_code == 422


async def test_quiet_messages_become_follow_ups_to_approve_in_the_days_review_thread(
    db_session, redis
):
    from app.agents.message_writer.agent import Message
    from app.conversations import approvals
    from app.conversations import repository as conversations_repository

    user, person = uuid.uuid4(), str(uuid.uuid4())
    top = _goal("Backend job", 1)
    api = _Api([top])
    api.quiet = [
        {
            "person_id": person,
            "person_name": "Eva Example",
            "person_title": "CTO",
            "domain": "acme.example",
            "company_name": "Acme",
            "last_subject": "Hello",
            "last_body": "Hi Eva, first note",
            "days_quiet": 8,
            "next_sequence": 1,
        }
    ]
    earlier: list[dict[str, Any]] = []

    async def write(**kwargs: Any) -> Message:
        earlier.append(kwargs["earlier"])
        return Message(subject="Re: Hello", body="Following up on my note")

    notes = await service.review(
        db_session, _Arq(), api, user_id=user, capability="cap", redis=redis, write=write
    )

    assert earlier == [{"subject": "Hello", "body": "Hi Eva, first note", "days_ago": 8}]
    thread = service.review_thread_id(user, datetime.now(UTC).date())
    cards = await conversations_repository.cards_for(db_session, user_id=user, thread_id=thread)
    assert [c["event"]["type"] for c in cards] == ["block", "block", "approval.required"]
    assert cards[1]["event"]["block"]["kind"] == "draft"
    taken = await approvals.take(redis, user_id=user, approval_id=cards[2]["event"]["approval_id"])
    assert taken["kind"] == "send_message"
    assert taken["payload"]["sequence_index"] == 1
    assert taken["payload"]["body"] == "Following up on my note"
    assert "follow-up" in " ".join(notes)


async def test_a_founder_goal_gets_first_messages_to_approve_in_the_review_thread(
    db_session, redis
):
    from app.agents.message_writer.agent import Message
    from app.conversations import approvals
    from app.conversations import repository as conversations_repository

    user, person = uuid.uuid4(), str(uuid.uuid4())
    goal = {**_goal("Customers for WAIVS", 1), "journey": "founder"}
    api = _Api([goal])
    api.fresh = [
        {
            "person_id": person,
            "person_name": "Ana Buyer",
            "person_title": "Head of Operations",
            "domain": "clinic.example",
            "company_name": "Clinic",
        }
    ]
    asked: list[Any] = []

    async def write(**kwargs: Any) -> Message:
        asked.append(kwargs["earlier"])
        return Message(subject="WAIVS for Clinic", body="Hi Ana, ...")

    await service.review(
        db_session, _Arq(), api, user_id=user, capability="cap", redis=redis, write=write
    )

    assert asked == [None]
    thread = service.review_thread_id(user, datetime.now(UTC).date())
    cards = await conversations_repository.cards_for(db_session, user_id=user, thread_id=thread)
    approval = next(c for c in cards if c["event"]["type"] == "approval.required")
    taken = await approvals.take(redis, user_id=user, approval_id=approval["event"]["approval_id"])
    assert (
        taken["payload"]["sequence_index"] == 0 and taken["payload"]["person_name"] == "Ana Buyer"
    )
