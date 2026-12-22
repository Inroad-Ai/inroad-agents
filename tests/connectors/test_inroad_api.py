"""The inroad-api tools a project uses: research status for its companies,
and drafts for exactly those companies, each with the person's capability."""

from __future__ import annotations

import json
import uuid

import httpx
import pytest

from app.connectors.inroad_api.client import InroadApiClient
from app.connectors.inroad_api.tools import DraftRefused, DraftRejected, InroadApi, NotSupported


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


async def test_a_job_search_run_is_opened_followed_and_profile_details_saved():
    seen: list[httpx.Request] = []
    run_id = uuid.uuid4()

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path.endswith("/job-seeker/runs"):
            return httpx.Response(201, json={"run_id": str(run_id)})
        if request.method == "POST":
            return httpx.Response(202)
        return httpx.Response(200, json={"status": "done", "counts": {"candidates": 2}})

    api, user, goal = _api(handler), uuid.uuid4(), uuid.uuid4()
    assert await api.open_job_search_run(user, goal) == run_id
    await api.start_job_search_stage(user, goal, run_id, "search")
    assert (await api.job_search_stage(user, goal, run_id, "search"))["status"] == "done"
    await api.update_profile_details(user, {"shifts": ["night"]})

    base = f"/internal/v1/users/{user}"
    stage = f"{base}/goals/{goal}/job-seeker/runs/{run_id}/stages/search"
    assert [(r.method, r.url.path) for r in seen] == [
        ("POST", f"{base}/goals/{goal}/job-seeker/runs"),
        ("POST", stage),
        ("GET", stage),
        ("PATCH", f"{base}/profile-details"),
    ]
    assert json.loads(seen[3].content) == {"shifts": ["night"]}
    assert all(r.headers["X-Inroad-Capability"] == "cap-1" for r in seen)


async def test_a_refused_message_says_why_and_an_old_api_is_told_apart():
    answers = iter(
        [
            httpx.Response(422, json={"error": {"code": "draft_rejected", "message": "too long"}}),
            httpx.Response(409, json={"error": {"code": "person_context_missing", "message": "x"}}),
            httpx.Response(404, json={"error": {"code": "http_error", "message": "Not Found"}}),
        ]
    )
    api = _api(lambda request: next(answers))
    user, goal, person = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()

    with pytest.raises(DraftRejected) as rejected:
        await api.submit_outreach(user, goal, person, 0, subject="s", message="m")
    with pytest.raises(DraftRefused) as refused:
        await api.outreach_brief(user, goal, person, 0)
    with pytest.raises(NotSupported):
        await api.outreach_brief(user, goal, person, 0)

    assert rejected.value.reason == "too long"
    assert refused.value.code == "person_context_missing"
