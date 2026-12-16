"""/v1/projects: preview a plan, start a project, read it back (its owner
only), pause, resume and approve it."""

from __future__ import annotations

import uuid
from typing import Any

from app.main import app
from app.projects import router as projects_router
from tests.runtime.fakes import FakeApi


class _Arq:
    def __init__(self) -> None:
        self.jobs: list[str] = []

    async def enqueue_job(self, name: str, *args: Any, **kwargs: Any) -> None:
        self.jobs.append(name)


class _Tools:
    def __init__(self, goal_id: uuid.UUID) -> None:
        self.api = FakeApi(goal_id)
        self.sourcing = None
        self.keys = None

    async def aclose(self) -> None:
        return None


def _wire(monkeypatch, redis) -> tuple[uuid.UUID, _Arq]:
    goal_id, arq = uuid.uuid4(), _Arq()
    app.state.arq, app.state.redis = arq, redis
    monkeypatch.setattr(projects_router, "build_tools", lambda capability=None: _Tools(goal_id))
    return goal_id, arq


async def test_start_read_pause_and_resume_a_project(api_client, redis, monkeypatch):
    goal_id, arq = _wire(monkeypatch, redis)
    user = str(uuid.uuid4())
    created = await api_client.post(
        "/v1/projects",
        json={
            "user_id": user,
            "goal_id": str(goal_id),
            "request": "Find 10 more like Acme",
            "capability": "c",
        },
    )
    assert created.status_code == 202, created.text
    body = created.json()
    assert body["status"] == "running" and body["steps"][0]["id"] == "find"
    assert body["steps"][-1]["asks"] is True and arq.jobs == ["run_project_job"]
    pid = body["id"]

    listed = await api_client.get("/v1/projects", params={"user_id": user})
    assert [p["id"] for p in listed.json()["items"]] == [pid]
    stranger = await api_client.get(f"/v1/projects/{pid}", params={"user_id": str(uuid.uuid4())})
    assert stranger.status_code == 404

    paused = await api_client.post(f"/v1/projects/{pid}/pause", json={"user_id": user})
    assert paused.json()["status"] == "paused"
    resumed = await api_client.post(
        f"/v1/projects/{pid}/resume", json={"user_id": user, "capability": "c2"}
    )
    assert resumed.json()["status"] == "running"
    not_ready = await api_client.post(f"/v1/projects/{pid}/approve", json={"user_id": user})
    assert not_ready.status_code == 409


async def test_a_project_needs_one_of_the_persons_goals(api_client, redis, monkeypatch):
    _wire(monkeypatch, redis)
    response = await api_client.post(
        "/v1/projects",
        json={
            "user_id": str(uuid.uuid4()),
            "goal_id": str(uuid.uuid4()),
            "request": "Find more",
            "capability": "c",
        },
    )
    assert response.status_code == 404


async def test_preview_shows_the_steps_and_the_search_before_anything_runs(
    api_client, redis, monkeypatch
):
    from app.catalog.plan import MissionSpec, PlanSpec

    goal_id, arq = _wire(monkeypatch, redis)

    async def make_plan(user_id, goal, profile, keys, request=None):
        plan = PlanSpec(
            missions=[MissionSpec(id="m1", agent="company_scout", brief={"query": "payments"})]
        )
        return plan, "fake:model"

    monkeypatch.setattr(projects_router, "make_plan", make_plan)
    response = await api_client.post(
        "/v1/projects/preview",
        json={
            "user_id": str(uuid.uuid4()),
            "goal_id": str(goal_id),
            "request": "Find 10 more like Acme",
            "capability": "c",
        },
    )
    body = response.json()
    assert body["name"] == "Find 10 more like Acme"
    assert [s["id"] for s in body["steps"]] == ["find", "research", "people", "draft", "review"]
    assert body["search"][0]["agent"] == "company_scout" and arq.jobs == []
