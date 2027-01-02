"""A failed provider hands the call to the next one. Real provider libraries against a
local server that answers per model name, so their own errors and streams are what is tested."""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import openai
import pytest
from langchain_core.tools import tool
from pydantic import BaseModel, SecretStr, ValidationError

from app.core.settings import settings
from app.llm.factory import build_chat_model, structured
from app.llm.output import answered_by, text_of
from app.llm.registry import ModelChoice
from app.observability.config import config
from app.observability.writer import writer

FIRST = "Qwen/first"
SECOND = "grok-second"


class Answer(BaseModel):
    count: int


class _Provider:
    """What each model answers: an HTTP status, or None for a good answer."""

    def __init__(self) -> None:
        self.status: dict[str, int | None] = {FIRST: None, SECOND: None}
        self.arguments = '{"count": 3}'
        self.asked: list[str] = []
        # Models that open the stream, send this text and then fail inside it.
        self.breaks_after: dict[str, str] = {}


@pytest.fixture
def provider(monkeypatch) -> Iterator[_Provider]:
    state = _Provider()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None: ...

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            model = body["model"]
            state.asked.append(model)
            if status := state.status[model]:
                self._send(status, "application/json", '{"error": {"message": "no"}}')
                return
            message: dict[str, Any] = {"role": "assistant", "content": f"from {model}"}
            if body.get("tool_choice"):
                call = {"name": "Answer", "arguments": state.arguments}
                message["tool_calls"] = [
                    {"index": 0, "id": "c1", "type": "function", "function": call}
                ]
            reply: dict[str, Any] = {"id": "r", "created": 1, "model": model}
            if body.get("stream"):
                if model in state.breaks_after:
                    message["content"] = state.breaks_after[model]
                choice = {"index": 0, "delta": message, "finish_reason": None}
                chunk = {**reply, "object": "chat.completion.chunk", "choices": [choice]}
                if model in state.breaks_after:
                    error = {"error": {"message": "no", "code": "credit_balance_exhausted"}}
                    lines = f"data: {json.dumps(chunk)}\n\ndata: {json.dumps(error)}\n\n"
                    self._send(200, "text/event-stream", lines)
                    return
                self._send(
                    200, "text/event-stream", f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
                )
                return
            choice = {"index": 0, "message": message, "finish_reason": "stop"}
            done = {**reply, "object": "chat.completion", "choices": [choice]}
            self._send(200, "application/json", json.dumps(done))

        def _send(self, status: int, kind: str, body: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body.encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/v1"
    monkeypatch.setattr(settings, "modelscope_base_url", url)
    monkeypatch.setattr(settings, "xai_base_url", url)
    yield state
    server.shutdown()
    server.server_close()


def _choice(*, fallback: bool = True) -> ModelChoice:
    second = ModelChoice("xai", SECOND, SecretStr("k2"), "platform")
    return ModelChoice(
        "modelscope", FIRST, SecretStr("k1"), "platform", (second,) if fallback else ()
    )


@tool
def look_up(name: str) -> str:
    """Look something up."""
    return name


@pytest.mark.parametrize("status", [400, 401, 402, 403, 404, 413, 429, 500, 503])
async def test_a_streamed_ask_call_moves_to_the_next_provider(provider, status, caplog):
    provider.status[FIRST] = status
    bound = build_chat_model(_choice()).bind_tools([look_up])
    with caplog.at_level(logging.WARNING):
        chunks = [chunk async for chunk in bound.astream("hi")]
    assert "".join(text_of(c) for c in chunks) == f"from {SECOND}"
    # Handed over at once, with no retry on the one that failed.
    assert provider.asked == [FIRST, SECOND]
    [record] = [r for r in caplog.records if r.message == "llm.call_failed"]
    assert record.extra_fields["model"] == f"modelscope:{FIRST} (platform)"


async def test_no_credits_said_inside_an_open_stream_moves_on(provider):
    """What OpenAI does: HTTP 200, an empty first chunk, then the error."""
    provider.breaks_after[FIRST] = ""
    bound = build_chat_model(_choice()).bind_tools([look_up])
    assert "".join([text_of(c) async for c in bound.astream("hi")]) == f"from {SECOND}"


async def test_an_answer_that_breaks_half_way_is_not_started_again(provider):
    provider.breaks_after[FIRST] = "Half an ans"
    said = []
    with pytest.raises(openai.APIError):
        async for chunk in build_chat_model(_choice()).astream("hi"):
            said.append(text_of(chunk))
    assert said == ["Half an ans"] and provider.asked == [FIRST]


async def test_the_first_provider_answers_while_it_works(provider):
    choice = _choice()
    answer = await build_chat_model(choice).ainvoke("hi")
    assert provider.asked == [FIRST]
    assert answered_by(answer, choice) == f"modelscope:{FIRST}"


async def test_the_answer_names_the_provider_that_wrote_it(provider):
    provider.status[FIRST] = 429
    choice = _choice()
    assert answered_by(await build_chat_model(choice).ainvoke("hi"), choice) == f"xai:{SECOND}"


async def test_when_every_provider_fails_the_first_error_is_raised(provider):
    provider.status = {FIRST: 429, SECOND: 400}
    with pytest.raises(openai.RateLimitError):
        await build_chat_model(_choice()).ainvoke("hi")


async def test_a_structured_answer_moves_to_the_next_provider(provider):
    provider.status[FIRST] = 429
    assert await structured(_choice(), Answer).ainvoke("hi") == Answer(count=3)
    assert provider.asked == [FIRST, SECOND]


async def test_an_answer_that_does_not_fit_is_not_an_outage(provider):
    provider.arguments = '{"count": "many"}'
    with pytest.raises(ValidationError):
        await structured(_choice(), Answer).ainvoke("hi")
    assert provider.asked == [FIRST]


async def test_without_a_fallback_the_error_is_raised(provider):
    provider.status[FIRST] = 401
    with pytest.raises(openai.AuthenticationError):
        await build_chat_model(_choice(fallback=False)).ainvoke("hi")
    assert provider.asked == [FIRST]


@pytest.fixture
def recorded(monkeypatch) -> list[dict[str, Any]]:
    """What the observability recorder saves (app/observability)."""
    rows: list[dict[str, Any]] = []
    monkeypatch.setattr(config, "langsmith_enabled", True)
    monkeypatch.setattr(config, "langsmith_envs", ["development"])
    monkeypatch.setattr(settings, "env", "development")
    monkeypatch.setattr(writer, "call", rows.append)
    return rows


def _told(rows: list[dict[str, Any]]) -> list[tuple[str, str, str]]:
    return [(r["provider"], r["model"], r["status"]) for r in rows]


@pytest.mark.parametrize("how", ["asked", "streamed", "structured"])
async def test_each_attempt_is_recorded_once_under_the_provider_that_made_it(
    provider, recorded, how
):
    provider.status[FIRST] = 429
    if how == "structured":
        await structured(_choice(), Answer).ainvoke("hi")
    elif how == "streamed":
        bound = build_chat_model(_choice()).bind_tools([look_up])
        assert [chunk async for chunk in bound.astream("hi")]
    else:
        await build_chat_model(_choice()).ainvoke("hi")
    assert _told(recorded) == [
        ("modelscope", FIRST, "rate_limited"),
        ("xai", SECOND, "ok"),
    ]


async def test_a_stream_that_fails_inside_is_recorded_as_failed(provider, recorded):
    provider.breaks_after[FIRST] = ""
    assert [chunk async for chunk in build_chat_model(_choice()).astream("hi")]
    assert _told(recorded) == [("modelscope", FIRST, "rate_limited"), ("xai", SECOND, "ok")]


async def test_a_fallbacks_answer_that_does_not_fit_is_recorded_once_as_invalid(provider, recorded):
    provider.status[FIRST] = 503
    provider.arguments = '{"count": "many"}'
    with pytest.raises(ValidationError):
        await structured(_choice(), Answer).ainvoke("hi")
    assert _told(recorded) == [
        ("modelscope", FIRST, "error"),
        ("xai", SECOND, "invalid_output"),
    ]
