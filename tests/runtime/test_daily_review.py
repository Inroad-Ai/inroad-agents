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

    async def enqueue_job(self, name: str, *args: Any, **kwargs: Any) -> None:
        self.jobs.append((name, *args))
        self.job_ids.append(kwargs.get("_job_id"))


class _Api(FakeApi):
    def __init__(self, goals: list[dict[str, Any]]) -> None:
        super().__init__(uuid.uuid4())
        self.goals = goals
        self.draft_calls: list[tuple[str, int]] = []

    async def context(self, user_id: uuid.UUID) -> dict[str, Any]:
        return {"profile": {}, "goals": self.goals, "saved_companies": []}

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
