"""The inroad-api tools a project uses: research status for its companies,
and drafts for exactly those companies, each with the person's capability."""

from __future__ import annotations

import json
import uuid

import httpx

from app.connectors.inroad_api.client import InroadApiClient
from app.connectors.inroad_api.tools import InroadApi


class _StubSigner:
    async def __call__(self, *, audience: str, scope: str) -> str:
        return "token"


def _api(handler) -> InroadApi:
    client = InroadApiClient(
        "http://api",
        "inroad-api",
        _StubSigner(),
        transport=httpx.MockTransport(handler),
        timeout=5.0,
        retry_wait_seconds=0,
    )
    return InroadApi(client, "cap-1")


async def test_company_status_asks_for_the_projects_domains():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200, json={"items": [{"domain": "a.example", "researched": True, "has_contact": False}]}
        )

    user, goal = uuid.uuid4(), uuid.uuid4()
    rows = await _api(handler).company_status(user, goal, ["a.example", "b.example"])

    assert rows[0]["domain"] == "a.example"
    assert seen[0].url.path == f"/internal/v1/users/{user}/goals/{goal}/companies/status"
    assert seen[0].url.params.get_list("domain") == ["a.example", "b.example"]
    assert seen[0].headers["X-Inroad-Capability"] == "cap-1"


async def test_drafts_can_be_limited_to_some_companies():
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"started": []})

    await _api(handler).draft_today(uuid.uuid4(), uuid.uuid4(), 2, domains=["a.example"])
    await _api(handler).draft_today(uuid.uuid4(), uuid.uuid4(), 3)

    assert bodies == [{"limit": 2, "domains": ["a.example"]}, {"limit": 3}]


async def test_a_project_asks_for_research_and_people_with_the_users_capability():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path.endswith("/research"):
            return httpx.Response(200, json={"queued": ["a.example"]})
        return httpx.Response(200, json={"items": [{"domain": "a.example", "outcome": "found"}]})

    user, goal = uuid.uuid4(), uuid.uuid4()
    api = _api(handler)
    assert await api.request_research(user, goal, ["a.example"]) == ["a.example"]
    assert (await api.find_people(user, goal, ["a.example"]))[0]["outcome"] == "found"
    assert [r.url.path.rsplit("/", 1)[-1] for r in seen] == ["research", "people"]
    assert all(r.headers["X-Inroad-Capability"] == "cap-1" for r in seen)
