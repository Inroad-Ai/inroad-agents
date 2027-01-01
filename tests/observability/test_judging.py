"""The judge, started from the admin console: the chosen model and key are used for that run
only, progress can be followed, and the scores land where the Evals tab reads them."""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from app.core.settings import settings
from app.main import app
from app.observability import judging
from app.observability.schemas import JudgeBatch, JudgeProgress
from evals.judge import model, providers
from evals.judge.cases import Found
from tests.evals.test_judge import _Judge, _turn, _verdict
from tests.observability.conftest import ADMIN, READ
from tests.observability.fake_langsmith import FakeLangSmith
from tests.support.service_tokens import bearer

URL = "/v1/observability/evals/judge"
EVALUATE = bearer("observability:evaluate", ADMIN)
KEY = "sk-typed-by-an-admin"


class _Redis:
    def __init__(self) -> None:
        self.kept: dict[str, bytes] = {}

    async def get(self, key: str) -> bytes | None:
        return self.kept.get(key)

    async def set(self, key: str, value: str, nx: bool = False, ex: int | None = None) -> bool:
        if nx and key in self.kept:
            return False
        self.kept[key] = value.encode()
        return True

    async def delete(self, key: str) -> None:
        self.kept.pop(key, None)

    async def expire(self, key: str, seconds: int) -> None: ...


@pytest.fixture
def langsmith(langsmith: FakeLangSmith) -> FakeLangSmith:
    """The turns were recorded earlier, so the agents' own project is there."""
    langsmith.projects["agents-test"] = str(uuid.uuid4())
    return langsmith


@pytest.fixture(autouse=True)
def redis(monkeypatch: pytest.MonkeyPatch) -> _Redis:
    fake = _Redis()
    monkeypatch.setattr(app.state, "redis", fake, raising=False)
    monkeypatch.setattr(
        judging,
        "JudgeConfig",
        lambda: model.JudgeConfig(_env_file=None),  # type: ignore[call-arg]
    )
    monkeypatch.setattr(judging, "SHOWN_WAIT_SECONDS", 0)
    return fake


def _judges(monkeypatch: pytest.MonkeyPatch, turns: list[Any], **replies: list[Any]) -> list[Any]:
    """Each model answers with its own replies. Returns what each was built with."""
    built: list[model.JudgeModel] = []

    def build(chosen: model.JudgeModel) -> Any:
        built.append(chosen)
        return _Judge(*replies[chosen.name])

    async def load(**_: Any) -> Found:
        return Found(turns, unnamed=1)

    monkeypatch.setattr(judging, "build", build)
    monkeypatch.setattr(judging, "load", load)
    return built


def _pick(name: str, provider: str = "openai", key: str | None = KEY) -> dict[str, Any]:
    return {"provider": provider, "model": name, "api_key": key}


async def _finished(client: Any, batch_id: str) -> dict[str, Any]:
    await asyncio.gather(*judging._tasks)
    found: dict[str, Any] = (await client.get(f"{URL}/batches/{batch_id}", headers=READ)).json()
    return found


async def test_two_models_score_the_same_turns_and_a_typed_key_is_kept_nowhere(
    api_client: Any,
    langsmith: FakeLangSmith,
    redis: _Redis,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    turns = [_turn("one"), _turn("two")]
    built = _judges(
        monkeypatch,
        turns,
        kind=[_verdict(), _verdict()],
        strict=[_verdict(), _verdict(grounded="no")],
    )
    body = {"judges": [_pick("kind"), _pick("strict", "anthropic")], "limit": 2, "days": 7}
    started = await api_client.post(URL, json=body, headers=EVALUATE)
    assert started.status_code == 202
    batch = await _finished(api_client, started.json()["batch_id"])

    assert (batch["status"], batch["error"], batch["turns"], batch["left_out"]) == (
        "done",
        None,
        2,
        1,
    )
    assert [(j["model"], j["scored"], j["passed"]) for j in batch["judges"]] == [
        ("kind", 2, 2),
        ("strict", 2, 1),
    ]
    assert [b.api_key.get_secret_value() for b in built] == [KEY, KEY]

    runs = (await api_client.get("/v1/observability/evals/runs", headers=READ)).json()["items"]
    mine = [r for r in runs if r["batch_id"] == batch["id"]]
    assert {(r["judge_provider"], r["judge_model"]) for r in mine} == {
        ("openai", "kind"),
        ("anthropic", "strict"),
    }
    assert {r["id"] for r in mine} == {j["run_id"] for j in batch["judges"]}
    assert {r["model"] for r in mine} == {"agent-model"}
    assert all(r["judge_tokens"] == 24 for r in mine)

    kept = f"{redis.kept}{langsmith.stored}{caplog.text}{batch}{runs}"
    assert KEY not in kept
    assert judging.RUNNING not in redis.kept


async def test_a_refused_key_says_so_and_does_not_lose_the_other_model(
    api_client: Any, langsmith: FakeLangSmith, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Refused(Exception):
        status_code = 401

    turns = [_turn(str(n)) for n in range(8)]
    _judges(
        monkeypatch,
        turns,
        bad=[Refused(KEY)] * 8,
        good=[_verdict() for _ in turns],
    )
    body = {"judges": [_pick("bad"), _pick("good")]}
    started = (await api_client.post(URL, json=body, headers=EVALUATE)).json()
    batch = await _finished(api_client, started["batch_id"])
    bad, good = batch["judges"]
    assert (bad["status"], bad["error"], bad["not_scored"]) == ("failed", "key_rejected", 8)
    assert bad["run_id"] is None
    assert (good["status"], good["scored"], batch["status"]) == ("done", 8, "done")


async def test_who_may_start_one_and_when(
    api_client: Any,
    langsmith: FakeLangSmith,
    redis: _Redis,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = {"judges": [_pick("m")]}
    assert (await api_client.post(URL, json=body, headers=READ)).status_code == 403

    def code(response: Any) -> tuple[int, str]:
        return response.status_code, response.json()["error"]["code"]

    no_key = {"judges": [_pick("m", key="  ")]}
    assert code(await api_client.post(URL, json=no_key, headers=EVALUATE)) == (
        422,
        "judge_key_missing",
    )
    twice = {"judges": [_pick("m"), _pick("m")]}
    refused = await api_client.post(URL, json=twice, headers=EVALUATE)
    assert refused.status_code == 422 and KEY not in refused.text

    redis.kept[judging.RUNNING] = str(uuid.uuid4()).encode()
    assert code(await api_client.post(URL, json=body, headers=EVALUATE)) == (
        409,
        "evaluation_running",
    )
    redis.kept.clear()
    monkeypatch.setattr(settings, "env", "production")
    assert code(await api_client.post(URL, json=body, headers=EVALUATE)) == (409, "evaluation_off")
    setup = (await api_client.get(URL, headers=READ)).json()
    assert (setup["available"], setup["reason"]) == (False, "production")


async def test_the_form_learns_which_keys_are_saved_but_never_the_key(
    api_client: Any, langsmith: FakeLangSmith, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "gemini_api_key", SecretStr("saved-secret"))
    response = await api_client.get(URL, headers=READ)
    found = {p["id"]: p["saved_key"] for p in response.json()["providers"]}
    assert found == {"openai": False, "anthropic": False, "gemini": True, "qwen": False}
    assert "saved-secret" not in response.text


async def test_nothing_to_score_and_a_lost_run_both_end(
    api_client: Any, langsmith: FakeLangSmith, redis: _Redis, monkeypatch: pytest.MonkeyPatch
) -> None:
    _judges(monkeypatch, [], m=[])
    started = (await api_client.post(URL, json={"judges": [_pick("m")]}, headers=EVALUATE)).json()
    batch = await _finished(api_client, started["batch_id"])
    assert (batch["status"], batch["error"]) == ("failed", "no_turns")

    # The process died: nothing renews the lock any more.
    lost = JudgeBatch(
        id=uuid.uuid4(),
        limit=5,
        days=7,
        started_at=datetime.now(UTC) - timedelta(hours=1),
        judges=[JudgeProgress(provider="openai", model="m", status="running")],
    )
    redis.kept[judging._key(lost.id)] = lost.model_dump_json().encode()
    found = (await api_client.get(f"{URL}/batches/{lost.id}", headers=READ)).json()
    assert (found["status"], found["error"]) == ("failed", "stopped")
    assert found["judges"][0]["status"] == "failed"
    missing = await api_client.get(f"{URL}/batches/{uuid.uuid4()}", headers=READ)
    assert missing.status_code == 404


async def test_stopping_the_service_ends_the_run(
    langsmith: FakeLangSmith, redis: _Redis, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Slow:
        async def ainvoke(self, messages: Any) -> Any:
            await asyncio.sleep(60)

    _judges(monkeypatch, [_turn()], m=[])
    monkeypatch.setattr(judging, "build", lambda chosen: Slow())
    asked = judging.JudgeStart.model_validate({"judges": [_pick("m")]})
    batch_id = await judging.start(redis, asked)  # type: ignore[arg-type]
    await asyncio.sleep(0.05)
    await judging.stop()
    batch = await judging.read(redis, batch_id)  # type: ignore[arg-type]
    assert batch is not None and (batch.status, batch.error) == ("failed", "stopped")
    assert judging.RUNNING not in redis.kept


@pytest.mark.parametrize(
    ("provider", "header", "body", "expected"),
    [
        (
            "openai",
            "authorization",
            {"data": [{"id": "gpt-b"}, {"id": "gpt-a"}, {"id": "text-embedding-3"}]},
            ["gpt-a", "gpt-b"],
        ),
        ("anthropic", "x-api-key", {"data": [{"id": "claude-x"}]}, ["claude-x"]),
        (
            "gemini",
            "x-goog-api-key",
            {
                "models": [
                    {"name": "models/g-1", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/g-old", "supportedGenerationMethods": ["countTokens"]},
                ]
            },
            ["g-1"],
        ),
    ],
)
async def test_a_providers_models_are_listed_with_the_key_in_a_header(
    provider: str, header: str, body: Any, expected: list[str]
) -> None:
    seen: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=body)

    found = await providers.list_models(provider, KEY, transport=httpx.MockTransport(answer))
    assert found == expected
    assert KEY in seen[0].headers[header] and KEY not in str(seen[0].url)


@pytest.mark.parametrize(
    ("status", "text", "reason"),
    [
        (401, "{}", "key_rejected"),
        (400, '{"error":{"message":"API key not valid."}}', "key_rejected"),
        (400, '{"error":{"message":"Your credit balance is too low"}}', "no_credit"),
        (500, "oops", "models_unavailable"),
        (200, "[]", "models_unavailable"),
    ],
)
async def test_why_models_could_not_be_listed(status: int, text: str, reason: str) -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(status, text=text))
    with pytest.raises(providers.ModelsNotListed) as raised:
        await providers.list_models("openai", KEY, transport=transport)
    assert raised.value.reason == reason


def test_a_failed_call_is_explained_in_our_own_words() -> None:
    def failed(text: str, **fields: Any) -> Any:
        return type("E", (Exception,), fields)(text)

    assert providers.why(failed("Your credit balance is too low", status_code=400)) == "no_credit"
    assert providers.why(failed("x", status_code=429, code="insufficient_quota")) == "no_credit"
    assert providers.why(failed("x", status_code=429)) == "rate_limited"
    assert providers.why(failed("API key not valid", status_code=400)) == "key_rejected"
    assert providers.why(failed("x", status_code=404)) == "model_not_found"
    assert providers.why(failed("x", status_code=400)) == "request_refused"
    assert providers.why(TimeoutError()) == "provider_unavailable"
    response = SimpleNamespace(status_code=401)
    assert providers.why(failed("x", response=response)) == "key_rejected"
