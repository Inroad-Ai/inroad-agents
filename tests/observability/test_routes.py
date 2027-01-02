"""What agents record, read back from LangSmith through the /v1/observability routes: only
with the observability:read scope, as a tree, with totals per model, paged, and with
failures and usage. A read that LangSmith breaks off is an error, never a shorter list."""

from __future__ import annotations

import re
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langsmith.utils import LangSmithRateLimitError

from app.main import app
from app.observability import content
from app.observability.callback import ModelCallRecorder, blocked_call
from app.observability.config import config
from app.observability.context import remember_identity
from app.observability.recorder import JobSpec, job, step
from app.observability.writer import jsonable, writer
from tests.observability.conftest import ADMIN, READ
from tests.observability.fake_langsmith import FakeLangSmith
from tests.support.service_tokens import API, bearer

USER = uuid.uuid4()


def _model(reply: AIMessage, provider: str = "openai", model: str = "gpt-4o-mini") -> Any:
    return GenericFakeChatModel(
        messages=iter([reply]),
        callbacks=[ModelCallRecorder(provider, model, "platform", "agent_planner")],
    )


def _reply(text: str, tokens_in: int, tokens_out: int) -> AIMessage:
    return AIMessage(
        text,
        usage_metadata={
            "input_tokens": tokens_in,
            "output_tokens": tokens_out,
            "total_tokens": tokens_in + tokens_out,
        },
    )


async def _goal_run(user_id: uuid.UUID = USER) -> None:
    async with job(
        "goal_run",
        JobSpec(user_id=user_id, thread_kind="plan", thread_id=str(uuid.uuid4())),
    ):
        async with step("agent", "planner"):
            await _model(_reply("plan", 1000, 100)).ainvoke("make a plan")
        async with step("agent", "research_session", mission_id="m1"):
            await _model(_reply("found", 500, 50), "gemini", "gemini-x").ainvoke("research")
            async with step("tool", "web_search", input={"query": "payments"}) as tool:
                tool.output = "8 results"
        async with step("agent", "match_saver") as saver:
            saver.failed = "mission_failed"
        blocked_call("budget_exceeded", role="agent_reader")


async def test_needs_the_observability_scope(api_client: Any) -> None:
    response = await api_client.get("/v1/observability/runs", headers=bearer("plans:read", ADMIN))
    assert response.json()["error"]["code"] == "insufficient_scope"


async def test_the_public_api_identity_cannot_read_observability(api_client: Any) -> None:
    response = await api_client.get(
        "/v1/observability/runs", headers=bearer("observability:read", API)
    )
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "caller_not_authorized"


async def test_every_route_asks_for_its_own_scope_and_caller(api_client: Any) -> None:
    paths = app.openapi()["paths"]
    found = [(m, p) for p in paths if p.startswith("/v1/observability") for m in paths[p]]
    assert len(found) == 18
    for method, path in found:
        url = re.sub(r"{\w+}", str(uuid.uuid4()), path)
        scope, other = "observability:read", "observability:evaluate"
        if method == "post":
            scope, other = other, scope
        assert (
            await api_client.request(method, url, headers={"Authorization": ""})
        ).status_code == 401, path
        for refused in (bearer(scope, API), bearer(other, ADMIN)):
            response = await api_client.request(method, url, headers=refused)
            assert response.status_code == 403, path


async def test_the_admin_key_reaches_no_other_route(api_client: Any) -> None:
    response = await api_client.get(
        f"/v1/plans/by-run/{uuid.uuid4()}/steps", headers=bearer("plans:read", ADMIN)
    )
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "caller_not_authorized"


async def test_a_run_is_saved_and_read_back_as_a_tree(
    api_client: Any, langsmith: FakeLangSmith
) -> None:
    remember_identity(USER, {"name": "Test Person", "email": "person@example.com"})
    await _goal_run()
    await writer.flush()

    page = (await api_client.get(f"/v1/observability/runs?user_id={USER}", headers=READ)).json()
    (run,) = page["items"]
    assert (run["kind"], run["status"], run["user_id"]) == ("goal_run", "done", str(USER))
    assert "person@example.com" not in str(langsmith.stored)
    assert (run["calls"], run["failed_calls"], run["failed_children"]) == (3, 1, 1)
    assert (run["input_tokens"], run["output_tokens"]) == (1500, 150)
    assert {(m["provider"], m["model"]) for m in run["models"]} == {
        ("openai", "gpt-4o-mini"),
        ("gemini", "gemini-x"),
        (None, None),
    }

    tree = (await api_client.get(f"/v1/observability/runs/{run['id']}", headers=READ)).json()
    planner, session, saver = tree["steps"]
    assert planner["name"] == "planner" and planner["calls"][0]["input_tokens"] == 1000
    assert session["children"][0]["name"] == "web_search"
    assert session["children"][0]["output"] == "8 results"
    assert (saver["status"], saver["error"]) == ("failed", "mission_failed")
    assert [c["status"] for c in tree["calls"]] == ["budget_exceeded"]

    call_id = planner["calls"][0]["id"]
    call = (await api_client.get(f"/v1/observability/calls/{call_id}", headers=READ)).json()
    assert call["input"][0]["data"]["content"] == "make a plan"
    assert call["output"]["data"]["content"] == "plan"
    assert (call["user_name"], call["role"]) == (None, "agent_planner")


async def test_usage_failures_and_one_user(api_client: Any, langsmith: FakeLangSmith) -> None:
    await _goal_run()
    await writer.flush()

    usage = (await api_client.get("/v1/observability/usage?group_by=model", headers=READ)).json()
    rows = {r["key"]: r for r in usage["rows"]}
    assert rows["openai:gpt-4o-mini"]["input_tokens"] >= 1000

    failures = (
        await api_client.get("/v1/observability/failures?status=budget_exceeded", headers=READ)
    ).json()
    assert any(f["user_id"] == str(USER) for f in failures["items"])

    person = (await api_client.get(f"/v1/observability/users/{USER}", headers=READ)).json()
    assert len(person["runs"]["items"]) >= 1
    assert sum(t["calls"] for t in person["totals"]) >= 3


async def test_runs_are_paged_newest_first(api_client: Any, langsmith: FakeLangSmith) -> None:
    someone = uuid.uuid4()
    for _ in range(3):
        await _goal_run(someone)
    await writer.flush()

    url = f"/v1/observability/runs?user_id={someone}&limit=2"
    first = (await api_client.get(url, headers=READ)).json()
    second = (await api_client.get(f"{url}&cursor={first['next_cursor']}", headers=READ)).json()
    ids = [r["id"] for r in first["items"] + second["items"]]
    assert len(ids) == len(set(ids)) == 3
    started = [r["started_at"] for r in first["items"] + second["items"]]
    assert started == sorted(started, reverse=True)


async def test_unknown_ids_and_bad_cursors(api_client: Any, langsmith: FakeLangSmith) -> None:
    missing = uuid.uuid4()
    assert (
        await api_client.get(f"/v1/observability/runs/{missing}", headers=READ)
    ).status_code == 404
    assert (
        await api_client.get(f"/v1/observability/calls/{missing}", headers=READ)
    ).status_code == 404
    bad = await api_client.get("/v1/observability/runs?cursor=nonsense", headers=READ)
    assert bad.status_code == 422


async def test_a_step_whose_worker_died_is_shown_as_abandoned(
    api_client: Any, langsmith: FakeLangSmith
) -> None:
    await _goal_run()
    await writer.flush()
    (root,) = [r for r in langsmith.stored.values() if r["name"] == "goal_run"]
    langsmith.of(root)["status"] = "running"
    root["end_time"] = None
    langsmith.age(root["id"], timedelta(minutes=20))
    running = await api_client.get("/v1/observability/runs?status=running", headers=READ)
    assert len(running.json()["items"]) == 1
    langsmith.age(root["id"], timedelta(hours=2))
    failed = await api_client.get("/v1/observability/runs?status=failed", headers=READ)
    assert [r["error"] for r in failed.json()["items"]] == ["abandoned"]


async def test_work_still_running_is_shown_with_only_its_own_labels(
    api_client: Any, langsmith: FakeLangSmith
) -> None:
    other = uuid.uuid4()
    chat = JobSpec(user_id=USER, thread_kind="chat", thread_id="t")
    async with job("chat_turn", chat), job("goal_run", JobSpec(user_id=other)):
        await writer.flush()
        for user, kind in ((USER, "chat_turn"), (other, "goal_run")):
            url = f"/v1/observability/runs?user_id={user}"
            (shown,) = (await api_client.get(url, headers=READ)).json()["items"]
            assert (shown["kind"], shown["status"]) == (kind, "running")
        url = "/v1/observability/runs?kind=goal_run"
        assert len((await api_client.get(url, headers=READ)).json()["items"]) == 1


PAGES = ("runs", "people", "usage", "failures", f"users/{USER}/goals", "evals/runs")


@pytest.mark.parametrize("page", PAGES)
async def test_a_broken_read_is_an_error_never_a_shorter_list(
    api_client: Any, langsmith: FakeLangSmith, page: str
) -> None:
    for _ in range(2):
        await _goal_run()
    await writer.flush()
    langsmith.fail = LangSmithRateLimitError("slow down")
    response = await api_client.get(f"/v1/observability/{page}", headers=READ)
    assert response.status_code == 504
    assert response.json()["error"]["code"] == "agent_record_unavailable"


async def test_switched_off_says_so(api_client: Any, langsmith: FakeLangSmith, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(config, "langsmith_enabled", False)
    response = await api_client.get("/v1/observability/runs", headers=READ)
    assert (response.status_code, response.json()["error"]["code"]) == (503, "agent_record_off")


async def test_no_records_yet_is_an_empty_page(api_client: Any, langsmith: FakeLangSmith) -> None:
    for page, key in (("runs", "items"), ("people", "items"), ("usage", "rows")):
        response = await api_client.get(f"/v1/observability/{page}", headers=READ)
        assert response.json()[key] == []


async def test_jobs_of_one_instant_are_paged_once_each(
    api_client: Any, langsmith: FakeLangSmith
) -> None:
    for _ in range(5):
        await _goal_run()
    await writer.flush()
    at = datetime.now(UTC) - timedelta(minutes=5)
    for run in langsmith.stored.values():
        run["start_time"] = at
    seen, cursor = [], ""
    for _ in range(3):
        url = f"/v1/observability/runs?limit=2{cursor}"
        page = (await api_client.get(url, headers=READ)).json()
        seen += [r["id"] for r in page["items"]]
        cursor = f"&cursor={page['next_cursor']}"
    assert len(seen) == len(set(seen)) == 5


async def test_history_in_every_time_slice_is_counted_once(
    api_client: Any, langsmith: FakeLangSmith
) -> None:
    ages = (0.1, 1.5, 5, 10, 20, 100, 170)
    for _ in ages:
        await _goal_run()
    await writer.flush()
    roots = [r for r in langsmith.stored.values() if r["name"] == "goal_run"]
    for run, days in zip(roots, ages, strict=True):
        langsmith.age(run["id"], timedelta(days=days))
    (person,) = (await api_client.get("/v1/observability/people", headers=READ)).json()["items"]
    assert person["runs"] == len(ages)


def test_nul_characters_are_dropped_and_odd_values_never_raise() -> None:
    assert jsonable({"text": "a\x00b"}) == {"text": "ab"}
    loop: list[Any] = []
    loop.append(loop)
    assert jsonable(loop) == {"unsaved": "list"}


async def test_usage_by_job_kind_has_latency(api_client: Any, langsmith: FakeLangSmith) -> None:
    await _goal_run()
    await writer.flush()

    usage = (await api_client.get("/v1/observability/usage?group_by=kind", headers=READ)).json()
    (row,) = usage["rows"]
    assert (row["key"], row["calls"]) == ("goal_run", 3)
    assert row["slowest_latency_ms"] is not None
    assert row["avg_latency_ms"] <= row["slowest_latency_ms"]


async def test_a_run_without_saved_output_shows_the_last_answer_never_our_instructions(
    api_client: Any, langsmith: FakeLangSmith
) -> None:
    await _goal_run()
    await writer.flush()

    page = (await api_client.get(f"/v1/observability/runs?user_id={USER}", headers=READ)).json()
    tree = await api_client.get(f"/v1/observability/runs/{page['items'][0]['id']}", headers=READ)
    # A goal run's first model input is the planner's instructions, not the person.
    assert tree.json()["input"] is None
    assert tree.json()["output"] == {"answer": "found"}


def test_message_text_is_read_from_any_saved_shape() -> None:
    saved_input = [
        [
            {"data": {"type": "system", "content": "rules"}},
            {"data": {"type": "human", "content": [{"text": "hello"}, {"type": "image"}]}},
        ]
    ]
    assert content.last_person_text(saved_input) == "hello"
    tool_reply = {"data": {"type": "AIMessageChunk", "content": [], "tool_calls": [{"name": "a"}]}}
    assert content.answer_text(tool_reply) == "Asked to use a"
    assert content.answer_text({"generations": [[{"message": {"content": "hi"}}]]}) == "hi"
    assert content.last_person_text(42) == "" and content.answer_text(None) == ""
    form = {"tool_calls": [{"name": "Tailoring", "args": {"changes": [1, 2], "title": "Go"}}]}
    assert content.answer_text(form) == "Tailoring: changes (2), title: Go"
    assert content.asked_text("goal_run", saved_input) == ""
    assert content.asked_text("chat_turn", saved_input) == "hello"
    assert content.described_input({"industry": "fintech", "goal_id": "g", "on": True}) == (
        "industry: fintech"
    )
