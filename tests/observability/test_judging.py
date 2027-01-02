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

    async def eval(self, script: str, count: int, key: str, owner: str, *args: Any) -> int:
        if self.kept.get(key) != owner.encode():
            return 0
        if not args:
            self.kept.pop(key)
        return 1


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


async def test_model_setup_failure_waits_for_the_other_judge(
    api_client: Any, langsmith: FakeLangSmith, monkeypatch: pytest.MonkeyPatch
) -> None:
    _judges(monkeypatch, [_turn()], bad=[], good=[_verdict()])
    good_finished = asyncio.Event()

    class SlowJudge(_Judge):
        async def ainvoke(self, messages: Any) -> Any:
            await asyncio.sleep(0.03)
            good_finished.set()
            return await super().ainvoke(messages)

    def build(chosen: model.JudgeModel) -> Any:
        if chosen.name == "bad":
            raise ValueError(KEY)
        return SlowJudge(_verdict())

    monkeypatch.setattr(judging, "build", build)
    body = {"judges": [_pick("bad"), _pick("good")]}
    started = (await api_client.post(URL, json=body, headers=EVALUATE)).json()
    batch = await _finished(api_client, started["batch_id"])
    assert good_finished.is_set()
    bad, good = batch["judges"]
    assert (bad["status"], bad["error"]) == ("failed", "provider_unavailable")
    assert (good["status"], good["scored"], batch["status"]) == ("done", 1, "done")
    assert KEY not in str(batch)


async def test_losing_the_lease_stops_work_without_deleting_the_new_lease(
    langsmith: FakeLangSmith, redis: _Redis, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, cancelled = asyncio.Event(), asyncio.Event()

    class Slow:
        async def ainvoke(self, messages: Any) -> Any:
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

    _judges(monkeypatch, [_turn()], m=[])
    monkeypatch.setattr(judging, "build", lambda chosen: Slow())
    monkeypatch.setattr(judging, "RENEW_SECONDS", 0.01)
    asked = judging.JudgeStart.model_validate({"judges": [_pick("m")]})
    batch_id = await judging.start(redis, asked)  # type: ignore[arg-type]
    next_batch = str(uuid.uuid4()).encode()
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        redis.kept[judging.RUNNING] = next_batch
        await asyncio.wait_for(cancelled.wait(), timeout=2)
        await asyncio.gather(*judging._tasks)
        assert redis.kept[judging.RUNNING] == next_batch
        batch = await judging.read(redis, batch_id)  # type: ignore[arg-type]
        assert batch is not None and (batch.status, batch.error) == ("failed", "stopped")
    finally:
        await judging.stop()
        # Cleanup itself must not remove the next batch's lock.
        assert redis.kept.get(judging.RUNNING) == next_batch


async def test_missing_saved_scores_never_look_done(
    langsmith: FakeLangSmith, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(judging, "SHOWN_TRIES", 1)
    with pytest.raises(TimeoutError):
        await judging._wait_until_shown(uuid.uuid4(), 1)


async def test_saved_scores_with_unavailable_confirmation_keep_their_run_link(
    api_client: Any, langsmith: FakeLangSmith, monkeypatch: pytest.MonkeyPatch
) -> None:
    _judges(monkeypatch, [_turn()], m=[_verdict()])

    async def not_shown(run_id: uuid.UUID, cases: int) -> None:
        raise TimeoutError("LangSmith read unavailable")

    monkeypatch.setattr(judging, "_wait_until_shown", not_shown)
    started = (await api_client.post(URL, json={"judges": [_pick("m")]}, headers=EVALUATE)).json()
    batch = await _finished(api_client, started["batch_id"])
    judge = batch["judges"][0]
    assert (judge["status"], judge["error"]) == ("failed", "record_unavailable")
    assert judge["run_id"] is not None


async def test_failed_initial_progress_write_releases_the_lease(
    langsmith: FakeLangSmith, redis: _Redis, monkeypatch: pytest.MonkeyPatch
) -> None:
    write = redis.set

    async def fail_progress(key: str, value: str, **kwargs: Any) -> bool:
        if key.startswith("agents:judge-batch:"):
            raise OSError("Redis unavailable")
        return await write(key, value, **kwargs)

    monkeypatch.setattr(redis, "set", fail_progress)
    asked = judging.JudgeStart.model_validate({"judges": [_pick("m")]})
    with pytest.raises(OSError):
        await judging.start(redis, asked)  # type: ignore[arg-type]
    assert judging.RUNNING not in redis.kept


async def test_progress_store_failure_stops_sibling_models_before_releasing_the_lease(
    langsmith: FakeLangSmith, redis: _Redis, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, cancelled = asyncio.Event(), asyncio.Event()
    waiting: asyncio.Task[Any] | None = None
    _judges(monkeypatch, [_turn()], broken=[], waiting=[])
    write = judging._write

    async def score_turns(redis: Any, batch: Any, judge: Any, turns: Any) -> None:
        nonlocal waiting
        if judge.progress.model == "broken":
            await entered.wait()
            raise OSError("synthetic progress store outage")
        waiting = asyncio.current_task()
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    async def failed_progress(redis: Any, batch: Any) -> None:
        if entered.is_set():
            raise OSError("synthetic progress store outage")
        await write(redis, batch)

    release = redis.eval

    async def checked_release(script: str, *args: Any) -> int:
        if script == judging._RELEASE:
            assert cancelled.is_set()
        return await release(script, *args)

    monkeypatch.setattr(judging, "_score_turns", score_turns)
    monkeypatch.setattr(judging, "_write", failed_progress)
    monkeypatch.setattr(redis, "eval", checked_release)
    asked = judging.JudgeStart.model_validate({"judges": [_pick("broken"), _pick("waiting")]})
    try:
        await judging.start(redis, asked)  # type: ignore[arg-type]
        results = await asyncio.wait_for(
            asyncio.gather(*judging._tasks, return_exceptions=True), timeout=2
        )
        assert len(results) == 1 and isinstance(results[0], OSError)
        assert cancelled.is_set()
        assert waiting is not None and waiting.done()
        assert judging.RUNNING not in redis.kept
    finally:
        if waiting is not None:
            waiting.cancel()
            await asyncio.gather(waiting, return_exceptions=True)
        await judging.stop()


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


@pytest.mark.parametrize("after_start", [False, True])
async def test_stopping_the_service_ends_the_run(
    langsmith: FakeLangSmith, redis: _Redis, monkeypatch: pytest.MonkeyPatch, after_start: bool
) -> None:
    class Slow:
        async def ainvoke(self, messages: Any) -> Any:
            await asyncio.sleep(60)

    _judges(monkeypatch, [_turn()], m=[])
    monkeypatch.setattr(judging, "build", lambda chosen: Slow())
    asked = judging.JudgeStart.model_validate({"judges": [_pick("m")]})
    batch_id = await judging.start(redis, asked)  # type: ignore[arg-type]
    if after_start:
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


@pytest.mark.parametrize(
    ("status", "text", "reason"),
    [
        (403, "Your API key was reported as leaked.", "key_leaked"),
        (403, "Your project has been denied access.", "project_denied"),
        (403, '{"reason": "SERVICE_DISABLED"}', "api_disabled"),
        (403, '{"reason": "API_KEY_SERVICE_BLOCKED"}', "key_restricted"),
        (403, "{}", "key_not_allowed"),
        (401, "{}", "key_rejected"),
        (429, "quota", None),
        (503, "busy", None),
    ],
)
async def test_a_gemini_key_is_tried_since_a_blocked_one_still_lists_models(
    status: int, text: str, reason: str | None
) -> None:
    names = ("g-pro", "g-flash-lite")
    listed = [
        {"name": f"models/{n}", "supportedGenerationMethods": ["generateContent"]} for n in names
    ]
    tried: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"models": listed})
        tried.append(request.url.path)
        return httpx.Response(status, text=text)

    transport = httpx.MockTransport(answer)
    if reason is None:
        assert await providers.list_models("gemini", KEY, transport=transport) == sorted(names)
    else:
        with pytest.raises(providers.ModelsNotListed) as raised:
            await providers.list_models("gemini", KEY, transport=transport)
        assert raised.value.reason == reason
    assert tried == ["/v1beta/models/g-flash-lite:generateContent"]


def test_a_failed_call_is_explained_in_our_own_words() -> None:
    def failed(text: str, **fields: Any) -> Any:
        return type("E", (Exception,), fields)(text)

    assert providers.why(failed("Your credit balance is too low", status_code=400)) == "no_credit"
    assert providers.why(failed("x", status_code=429, code="insufficient_quota")) == "no_credit"
    assert providers.why(failed("x", status_code=429)) == "rate_limited"
    assert providers.why(failed("API key not valid", status_code=400)) == "key_rejected"
    assert providers.why(failed("x", status_code=403)) == "key_not_allowed"
    assert providers.why(failed("x", status_code=404)) == "model_not_found"
    assert providers.why(failed("x", status_code=400)) == "request_refused"
    assert providers.why(TimeoutError()) == "provider_unavailable"
    response = SimpleNamespace(status_code=401)
    assert providers.why(failed("x", response=response)) == "key_rejected"
