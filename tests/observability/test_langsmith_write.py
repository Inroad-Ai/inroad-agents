"""What is sent to LangSmith: every record of a job as one tree, off by default, never
outside its environments, secrets and identity hidden."""

from __future__ import annotations

import time
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel, GenericFakeChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatResult
from langchain_core.tools import tool
from pydantic import SecretStr, ValidationError

from app.core.settings import settings
from app.observability import callback, langsmith_write
from app.observability.callback import ModelCallRecorder, blocked_call, watch_tools
from app.observability.config import ObservabilityConfig, config
from app.observability.context import remember_identity
from app.observability.private import without_contacts, without_person
from app.observability.recorder import JobSpec, approval_asked, job, skipped, step
from app.observability.writer import writer

USER = uuid.UUID("00000000-0000-4000-8000-0000000000a1")


class _Sent:
    """Stands in for LangSmith's client and keeps what it was given."""

    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []
        self.updated: dict[uuid.UUID, dict[str, Any]] = {}

    def create_run(self, name: str, inputs: Any, run_type: str, **fields: Any) -> None:
        self.created.append({"name": name, "inputs": inputs, "run_type": run_type, **fields})

    def update_run(self, run_id: uuid.UUID, **fields: Any) -> None:
        self.updated[run_id] = fields

    def wait(self) -> None:
        writer._pool.submit(lambda: None).result(timeout=5)


def _recorder() -> ModelCallRecorder:
    return ModelCallRecorder("openai", "fake-model", "platform", "agent_reader")


def _model(reply: AIMessage) -> GenericFakeChatModel:
    return GenericFakeChatModel(messages=iter([reply]), callbacks=[_recorder()])


class _Failing(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "failing"

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:
        raise RuntimeError("down")


def _spec(text: str) -> JobSpec:
    return JobSpec(user_id=USER, thread_kind="plan", thread_id="plan-1", input={"text": text})


@pytest.fixture
def langsmith_on(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(config, "langsmith_enabled", True)
    monkeypatch.setattr(config, "langsmith_api_key", SecretStr("ls-test-key"))
    monkeypatch.setattr(config, "langsmith_envs", ["development", "staging"])
    monkeypatch.setattr(settings, "env", "development")
    langsmith_write.client.cache_clear()
    langsmith_write._warn_off_here.cache_clear()
    yield
    langsmith_write.client.cache_clear()


@pytest.fixture
def sent(langsmith_on: None, monkeypatch: pytest.MonkeyPatch) -> _Sent:
    fake = _Sent()
    monkeypatch.setattr(writer, "_get_client", lambda: fake)
    return fake


def test_secret_fields_are_hidden_but_token_counts_stay() -> None:
    value = {
        "api_key": "a",
        "phone": "020 7946 0958",
        "capability": "cap-1",
        "Authorization": "b",
        "headers": {"x-api-key": "c", "cookie": "d"},
        "messages": [{"content": "hello", "refresh_token": "e"}],
        "usage_metadata": {"input_tokens": 10, "output_tokens": 5},
        "llm_output": {"token_usage": {"total_tokens": 15}},
    }
    assert langsmith_write.hide_secrets(value) == {
        "api_key": "hidden",
        "phone": "hidden",
        "capability": "hidden",
        "Authorization": "hidden",
        "headers": {"x-api-key": "hidden", "cookie": "hidden"},
        "messages": [{"content": "hello", "refresh_token": "hidden"}],
        "usage_metadata": {"input_tokens": 10, "output_tokens": 5},
        "llm_output": {"token_usage": {"total_tokens": 15}},
    }


def test_long_text_is_not_cut() -> None:
    text = "x" * 50_000
    assert langsmith_write.hide_secrets({"content": text}) == {"content": text}


def test_the_users_name_and_email_are_hidden_but_other_people_stay() -> None:
    body = {"user": {"name": "Ada Example", "email": "ada@example.com"}, "people": [{"name": "Bo"}]}
    assert langsmith_write.hide_secrets(body) == {
        "user": {"name": "hidden", "email": "hidden"},
        "people": [{"name": "Bo"}],
    }
    text = {"a": ["Dear ada example, wrote ADA@example.com", "Adaline Examples"]}
    assert without_person(text, "Ada Example", "ada@example.com") == {
        "a": ["Dear [name], wrote [email]", "Adaline Examples"]
    }
    assert without_person("I will go", "Will", None) == "I will go"


async def test_the_whole_job_is_one_trace_with_the_same_tree(sent: _Sent) -> None:
    remember_identity(USER, {"name": "Ada Example", "email": "ada@example.com"})
    async with job("goal_run", _spec("Find work for ada@example.com")) as top:
        async with step("agent", "scout", input={"brief": "x"}, mission_id="m1"):
            async with step("data_call", "sourcing POST /v1/jobs", input={"q": 1}) as data_call:
                data_call.output, data_call.failed = {"status": 503}, "http_503"
            await _model(AIMessage("found two")).ainvoke([HumanMessage("Ada Example asks")])
        skipped("agent", "writer", reason="scout failed")
        approval_asked("ap-1", {"action": "send_email", "api_key": "k"})
        top.output = {"saved": 2}
    sent.wait()

    runs = {r["name"]: r for r in sent.created}
    root, scout = runs["goal_run"], runs["scout"]
    data, model = runs["Send jobs (sourcing)"], runs["fake-model"]
    assert set(runs) == {
        "goal_run", "scout", "Send jobs (sourcing)", "fake-model", "writer", "send_email"
    }  # fmt: skip
    assert {r["trace_id"] for r in runs.values()} == {root["id"]}
    assert root["parent_run_id"] is None and scout["parent_run_id"] == root["id"]
    assert data["parent_run_id"] == model["parent_run_id"] == scout["id"]
    assert runs["writer"]["parent_run_id"] == runs["send_email"]["parent_run_id"] == root["id"]
    assert model["dotted_order"].startswith(scout["dotted_order"] + ".")
    assert (root["run_type"], data["run_type"], model["run_type"]) == ("chain", "tool", "llm")

    assert root["inputs"] == {"text": "Find work for [email]"}
    assert model["inputs"]["messages"][0]["content"] == "[name] asks"
    assert model["outputs"]["content"] == "found two"
    assert "skipped" in runs["writer"]["tags"] and runs["writer"]["end_time"]
    metadata = scout["extra"]["metadata"]
    assert (metadata["thread_id"], metadata["user_id"]) == ("plan-1", str(USER))
    assert metadata["mission_id"] == "m1"
    assert data["extra"]["metadata"]["step"] == "sourcing POST /v1/jobs"

    ends = sent.updated
    assert ends[data["id"]]["error"] == "http_503"
    assert ends[data["id"]]["outputs"] == {"status": 503}
    assert ends[root["id"]]["error"] is None and ends[root["id"]]["outputs"] == {"saved": 2}
    assert "Ada" not in str((sent.created, sent.updated))
    assert "ada@example.com" not in str((sent.created, sent.updated))


async def test_every_tool_and_model_call_is_sent_and_closed(sent: _Sent) -> None:
    @tool
    async def lookup(word: str) -> str:
        """Looks a word up."""
        if word == "bad":
            raise ValueError("no")
        await _model(AIMessage("inner")).ainvoke("hi")
        return "fine"

    watch_tools([lookup])
    async with job("chat_turn", _spec("hi")):
        await lookup.ainvoke({"word": "good"})
        with pytest.raises(ValueError):
            await lookup.ainvoke({"word": "bad"})
        with pytest.raises(RuntimeError):
            await _Failing(callbacks=[_recorder()]).ainvoke("hi")
        blocked_call("budget_exceeded", role="writer")
    sent.wait()

    assert len(sent.created) == 6
    assert [u["error"] for u in sent.updated.values()] == [None, "ValueError", None]
    errors = [r["error"] for r in sent.created if r.get("error")]
    assert errors == ["error: RuntimeError", "budget_exceeded"]


async def test_a_name_learned_after_the_job_began_is_taken_out_of_its_input(sent: _Sent) -> None:
    newcomer = uuid.uuid4()
    async with job("chat_turn", JobSpec(user_id=newcomer, input={"text": "I am Zoe Quill"})):
        sent.wait()
        assert sent.created[0]["inputs"] == {}  # waits: nothing knows the name yet
        remember_identity(newcomer, {"name": "Zoe Quill", "email": "zoe@example.com"})
    sent.wait()
    (end,) = sent.updated.values()
    assert end["inputs"] == {"text": "I am [name]"}
    assert end["extra"]["metadata"]["person_hidden"] is True


async def test_emails_and_phone_numbers_of_anyone_are_taken_out(sent: _Sent) -> None:
    nameless = uuid.uuid4()
    remember_identity(nameless, {"name": None})
    async with job("intake", JobSpec(user_id=nameless, input={"answer": "bo@example.com"})) as top:
        await _model(AIMessage("Call +44 20 7946 0958")).ainvoke("I am at bo@example.com")
        top.output = {"contact": {"found": "+44 (0)20 7946 0958", "title": "CTO"}}
    sent.wait()
    everything = str((sent.created, sent.updated))
    assert "bo@example.com" not in everything and "7946" not in everything
    assert "CTO" in everything


def test_a_very_long_word_is_searched_quickly() -> None:
    text = "x" * 300_000
    started = time.perf_counter()
    assert without_contacts(text) == text
    assert time.perf_counter() - started < 2


async def test_a_persons_name_never_changes_our_own_labels(sent: _Sent) -> None:
    person = uuid.uuid4()
    remember_identity(person, {"name": "chat user", "email": "c@example.com"})
    async with job("chat_turn", JobSpec(user_id=person, thread_kind="chat", thread_id="t")):
        await _model(AIMessage("ok")).ainvoke("hi chat user")
    sent.wait()
    root, call = sent.created
    assert root["extra"]["metadata"]["thread_kind"] == "chat"
    assert call["inputs"]["messages"] == [{"role": "user", "content": "hi [name]"}]


async def test_attached_files_and_pictures_are_left_out(sent: _Sent) -> None:
    @tool
    async def read_file(file: str) -> str:
        """Reads a file."""
        return "SECRET LEASE"

    watch_tools([read_file])
    ask = AIMessage("", tool_calls=[{"name": "read_file", "args": {"file": "f1"}, "id": "c1"}])
    listed = 'Files:\n{"id": "f1", "name": "lease.pdf", "outline": "SECRET COLUMN"}\nEnd'
    picture = {"type": "image", "base64": "SECRETPIXELS", "mime_type": "image/jpeg"}
    async with job("chat_turn", _spec("read it")):
        await read_file.ainvoke({"file": "f1"})
        await _model(AIMessage("It says pay monthly.")).ainvoke(
            [SystemMessage(listed), HumanMessage("read it"), ask,
             ToolMessage("SECRET LEASE", tool_call_id="c1")]
        )  # fmt: skip
        await _model(AIMessage("SECRET picture text")).ainvoke(
            [HumanMessage([{"type": "text", "text": "what is this"}, picture])]
        )
    sent.wait()
    everything = str((sent.created, sent.updated))
    assert "SECRET" not in everything
    assert "what is this" in everything and "It says pay monthly." in everything


async def test_a_model_call_carries_tokens_cost_price_name_and_tools(sent: _Sent) -> None:
    now = datetime.now(UTC)
    nameless = uuid.uuid4()
    remember_identity(nameless, {"name": None})  # text goes only for a known person
    row = {
        **callback.context_fields(),
        "user_id": nameless,
        "id": uuid.uuid4(), "created_at": now, "role": "writer", "provider": "gemini",
        "model": "gemini-3.5-flash-lite", "key_source": "platform", "prompt_name": "concierge",
        "prompt_version": "v1", "input_tokens": 100, "output_tokens": 20, "cached_tokens": 40,
        "reasoning_tokens": 5, "tokens_estimated": False, "cost_usd": Decimal("0.0012"),
        "latency_ms": 900, "ttft_ms": 200, "status": "ok", "error_class": None,
        "input": [{"type": "unknown", "data": {}}], "output": None, "tools": [{"name": "t"}],
    }  # fmt: skip
    writer.call(row)
    sent.wait()

    (run,) = sent.created
    metadata = run["extra"]["metadata"]
    assert metadata["usage_metadata"] == {
        "input_tokens": 100,
        "output_tokens": 20,
        "total_tokens": 120,
        "input_token_details": {"cache_read": 40},
        "output_token_details": {"reasoning": 5},
        "total_cost": 0.0012,
    }
    assert metadata["ls_provider"] == "google_genai"
    assert metadata["ls_model_name"] == "gemini-3.5-flash-lite"
    assert metadata["prompt_name"] == "concierge"
    assert run["extra"]["invocation_params"] == {"tools": [{"name": "t"}]}
    assert run["end_time"] - run["start_time"] == timedelta(milliseconds=900)
    assert run["events"][0]["time"] == now + timedelta(milliseconds=200)
    # A message shape we do not know is kept as it was saved.
    assert run["inputs"] == {"messages": row["input"]}


async def test_a_chat_turn_shows_what_the_person_was_told(sent: _Sent) -> None:
    async with job("chat_turn", JobSpec(user_id=USER, thread_kind="chat", thread_id="t-1")):
        await _model(AIMessage("first")).ainvoke("hi")
        await _model(AIMessage("Here is your answer")).ainvoke("hi")
    sent.wait()
    (end,) = sent.updated.values()
    assert end["outputs"] == {"answer": "Here is your answer"}


async def test_a_chat_turn_that_stopped_at_a_tool_shows_no_answer(sent: _Sent) -> None:
    ask = AIMessage("", tool_calls=[{"name": "web_search", "args": {}, "id": "c1"}])
    async with job("chat_turn", JobSpec(user_id=USER, thread_kind="chat", thread_id="t-1")):
        await _model(ask).ainvoke("hi")
    sent.wait()
    (end,) = sent.updated.values()
    assert end["outputs"] == {}


async def test_off_or_in_production_sends_nothing(
    sent: _Sent, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "env", "production")
    async with job("goal_run", _spec("x")):
        pass
    monkeypatch.setattr(settings, "env", "development")
    monkeypatch.setattr(config, "langsmith_enabled", False)
    async with job("goal_run", _spec("x")):
        pass
    sent.wait()
    assert sent.created == [] and sent.updated == {}


async def test_a_langsmith_failure_never_reaches_the_job(
    sent: _Sent, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: Any, **kwargs: Any) -> None:
        raise ConnectionError("down")

    monkeypatch.setattr(sent, "create_run", broken)
    async with job("goal_run", _spec("x")) as top:
        top.output = "done"
    sent.wait()
    assert len(sent.updated) == 1


def test_the_real_client_hides_secrets(langsmith_on: None) -> None:
    client = langsmith_write.client()
    assert client._hide_inputs is langsmith_write.hide_secrets
    assert client._hide_outputs is langsmith_write.hide_secrets
    assert client._hide_metadata is langsmith_write.hide_secrets


def test_langchain_tracing_switches_are_refused() -> None:
    with pytest.raises(ValidationError, match="LANGSMITH_ENABLED"):
        ObservabilityConfig(_env_file=None, langsmith_tracing=True)  # type: ignore[call-arg]
    with pytest.raises(ValidationError, match="LANGSMITH_ENABLED"):
        ObservabilityConfig(_env_file=None, langchain_tracing_v2=True)  # type: ignore[call-arg]


def test_enabled_without_a_key_is_refused() -> None:
    with pytest.raises(ValidationError, match="LANGSMITH_API_KEY"):
        ObservabilityConfig(_env_file=None, langsmith_enabled=True)  # type: ignore[call-arg]
