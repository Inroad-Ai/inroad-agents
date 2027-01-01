"""What gets recorded: jobs, steps, tools, data calls and every model call
(ok or failed), with the right parent, and never a secret. What the
recorder hands to the sender is captured here; test_langsmith_write.py covers sending."""

from __future__ import annotations

import asyncio
import uuid
from decimal import Decimal
from typing import Any

import httpx
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatResult
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import StructuredTool

from app.connectors.base import ServiceClient
from app.connectors.inroad_api.client import InroadApiClient
from app.connectors.inroad_api.tools import InroadApi
from app.core.settings import settings
from app.llm.budget import BudgetExceeded, LLMBudget
from app.llm.registry import LLMNotConfigured, platform_choice
from app.llm.roles import AgentRole
from app.observability.callback import ModelCallRecorder, watch_tools
from app.observability.config import config
from app.observability.context import remember_identity, remember_prompt
from app.observability.recorder import JobSpec, job, observed_job, observed_step, skipped, step
from app.observability.writer import writer
from app.prompts.loader import Prompt
from app.streaming.emitter import Emitter
from app.streaming.events import ApprovalRequired, ErrorEvent

USER = uuid.UUID("00000000-0000-4000-8000-000000000001")


@pytest.fixture
def ops(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Any]]:
    seen: list[tuple[str, Any]] = []
    monkeypatch.setattr(config, "langsmith_enabled", True)
    monkeypatch.setattr(config, "langsmith_envs", ["development"])
    monkeypatch.setattr(settings, "env", "development")
    monkeypatch.setattr(writer, "open_step", lambda row: seen.append(("step", row)))
    monkeypatch.setattr(writer, "close_step", lambda *closed: seen.append(("close", closed)))
    monkeypatch.setattr(writer, "call", lambda row: seen.append(("call", row)))
    return seen


def _steps(ops: list[tuple[str, Any]]) -> list[dict[str, Any]]:
    return [data for kind, data in ops if kind == "step"]


def _calls(ops: list[tuple[str, Any]]) -> list[dict[str, Any]]:
    return [data for kind, data in ops if kind == "call"]


def _closes(ops: list[tuple[str, Any]]) -> dict[uuid.UUID, dict[str, Any]]:
    return {data[0]: data[1] for kind, data in ops if kind == "close"}


def _recorder() -> ModelCallRecorder:
    return ModelCallRecorder("openai", "gpt-4o-mini", "platform", AgentRole.READER.value)


def _model(*replies: AIMessage) -> GenericFakeChatModel:
    return GenericFakeChatModel(messages=iter(replies), callbacks=[_recorder()])


def _spec() -> JobSpec:
    return JobSpec(user_id=USER, thread_kind="plan", thread_id="plan-1", input={"request": "x"})


class _RateLimited(Exception):
    status_code = 429


class _Failing(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "failing"

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:
        raise _RateLimited("slow down")


async def test_model_call_is_saved_in_full_under_its_step(ops: list[tuple[str, Any]]) -> None:
    remember_identity(USER, {"name": "Test Person", "email": "person@example.com"})
    remember_prompt(Prompt(name="demo_prompt", text="You are a demo agent.", version="v1"))
    async with job("goal_run", _spec()), step("agent", "research_session", mission_id="m1"):
        await _model(AIMessage("hello there")).ainvoke(
            [SystemMessage("You are a demo agent. Today is Monday."), HumanMessage("hi")]
        )

    (call,) = _calls(ops)
    job_row, agent_row = _steps(ops)
    assert call["job_id"] == job_row["id"] and call["step_id"] == agent_row["id"]
    assert (call["agent"], call["mission_id"], call["role"]) == (
        "research_session",
        "m1",
        "agent_reader",
    )
    assert (call["provider"], call["model"], call["key_source"]) == (
        "openai",
        "gpt-4o-mini",
        "platform",
    )
    assert (call["prompt_name"], call["prompt_version"]) == ("demo_prompt", "v1")
    assert (call["user_name"], call["user_email"]) == ("Test Person", "person@example.com")
    assert [m["data"]["content"] for m in call["input"]] == [
        "You are a demo agent. Today is Monday.",
        "hi",
    ]
    assert call["output"]["data"]["content"] == "hello there"
    assert call["status"] == "ok" and call["latency_ms"] >= 0
    # The fake model sends no token counts: estimated, and marked so.
    assert call["tokens_estimated"] is True


async def test_tokens_and_cost_come_from_the_provider(ops: list[tuple[str, Any]]) -> None:
    reply = AIMessage(
        "ok",
        usage_metadata={
            "input_tokens": 1000,
            "output_tokens": 500,
            "total_tokens": 1500,
            "input_token_details": {"cache_read": 200},
            "output_token_details": {"reasoning": 50},
        },
    )
    async with job("goal_run", _spec()):
        await _model(reply).ainvoke("hi")

    (call,) = _calls(ops)
    assert (call["input_tokens"], call["output_tokens"]) == (1000, 500)
    assert (call["cached_tokens"], call["reasoning_tokens"]) == (200, 50)
    assert call["tokens_estimated"] is False
    # 800 fresh x 0.15 + 200 cached x 0.075 + 500 out x 0.60, per million.
    assert call["cost_usd"] == Decimal("0.000435")


async def test_a_user_key_has_no_cost_for_us(ops: list[tuple[str, Any]]) -> None:
    reply = AIMessage(
        "ok", usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
    )
    model = GenericFakeChatModel(
        messages=iter([reply]),
        callbacks=[ModelCallRecorder("openai", "gpt-4o-mini", "user", "agent_writer")],
    )
    await model.ainvoke("hi")
    assert _calls(ops)[0]["cost_usd"] is None


async def test_a_rate_limited_call_is_saved_and_the_error_is_unchanged(
    ops: list[tuple[str, Any]],
) -> None:
    model = _Failing(callbacks=[_recorder()])
    async with job("goal_run", _spec()):
        with pytest.raises(_RateLimited):
            await model.ainvoke([HumanMessage("find companies")])

    (call,) = _calls(ops)
    assert (call["status"], call["error_class"]) == ("rate_limited", "_RateLimited")
    assert call["input"][0]["data"]["content"] == "find companies"
    assert call["output"] is None


async def test_a_reply_that_fails_the_schema_is_saved_once_as_invalid_output(
    ops: list[tuple[str, Any]],
) -> None:
    recorder = _recorder()

    def parse(message: AIMessage) -> dict[str, Any]:
        raise ValueError("not the schema")

    model = GenericFakeChatModel(messages=iter([AIMessage("garbage")]), callbacks=[recorder])
    chain = (model | RunnableLambda(parse)).with_config(callbacks=[recorder])
    with pytest.raises(ValueError):
        await chain.ainvoke("plan this")

    (call,) = _calls(ops)
    assert (call["status"], call["error_class"]) == ("invalid_output", "ValueError")
    assert call["output"]["data"]["content"] == "garbage"


async def test_a_structured_call_that_parses_is_saved_once_as_ok(
    ops: list[tuple[str, Any]],
) -> None:
    recorder = _recorder()
    model = GenericFakeChatModel(messages=iter([AIMessage("fine")]), callbacks=[recorder])
    chain = (model | RunnableLambda(lambda m: {"text": m.content})).with_config(
        callbacks=[recorder]
    )
    assert await chain.ainvoke("plan this") == {"text": "fine"}
    assert [c["status"] for c in _calls(ops)] == ["ok"]


async def test_a_streamed_call_records_time_to_first_token(ops: list[tuple[str, Any]]) -> None:
    chunks = [c async for c in _model(AIMessage("one two three")).astream("hi")]
    assert chunks
    (call,) = _calls(ops)
    assert call["ttft_ms"] is not None and call["status"] == "ok"


async def test_calls_never_sent_are_saved(ops: list[tuple[str, Any]]) -> None:
    async with job("chat_turn", _spec()):
        with pytest.raises(BudgetExceeded):
            LLMBudget(0).reserve()
        with pytest.raises(LLMNotConfigured):
            platform_choice(AgentRole.PLANNER)

    budget, missing = _calls(ops)
    assert budget["status"] == "budget_exceeded" and budget["job_id"] is not None
    assert (missing["status"], missing["role"]) == ("not_configured", "agent_planner")


async def test_no_secret_is_saved(ops: list[tuple[str, Any]]) -> None:
    recorder = _recorder()
    run_id = uuid.uuid4()
    await recorder.on_chat_model_start(
        {"kwargs": {"api_key": "sk-test-secret"}},
        [[HumanMessage("hi")]],
        run_id=run_id,
        invocation_params={"api_key": "sk-test-secret", "model": "gpt-4o-mini"},
    )
    await recorder.on_llm_error(RuntimeError("boom"), run_id=run_id)
    assert "sk-test-secret" not in repr(ops)


async def test_parallel_children_keep_their_own_parent(ops: list[tuple[str, Any]]) -> None:
    async def child(name: str) -> None:
        async with step("agent", name), step("tool", f"{name}_tool"):
            await asyncio.sleep(0)

    async with job("goal_run", _spec()):
        await asyncio.gather(child("a"), child("b"))

    by_name = {s["name"]: s for s in _steps(ops)}
    assert by_name["a_tool"]["parent_id"] == by_name["a"]["id"]
    assert by_name["b_tool"]["parent_id"] == by_name["b"]["id"]
    assert by_name["a"]["parent_id"] == by_name["goal_run"]["id"]


async def test_a_job_that_raises_or_reports_an_error_ends_failed(
    ops: list[tuple[str, Any]],
) -> None:
    with pytest.raises(LookupError):
        async with job("goal_run", _spec()):
            raise LookupError("goal not found")

    class _Log:
        async def append(self, key: str, event: Any) -> None:
            return None

    async with job("chat_turn", _spec()):
        await Emitter(_Log(), "k").emit(ErrorEvent(code="llm_not_configured"))  # type: ignore[arg-type]

    raised, reported = (_closes(ops)[s["id"]] for s in _steps(ops))
    assert (raised["status"], raised["error"]) == ("failed", "LookupError")
    assert (reported["status"], reported["error"]) == ("failed", "llm_not_configured")


async def test_an_approval_request_is_a_step_with_its_id(ops: list[tuple[str, Any]]) -> None:
    class _Log:
        async def append(self, key: str, event: Any) -> None:
            return None

    async with job("chat_turn", _spec()):
        await Emitter(_Log(), "k").emit(  # type: ignore[arg-type]
            ApprovalRequired(approval_id="ap-1", block={"action": "send_outreach"})
        )

    approval = _steps(ops)[1]
    assert (approval["kind"], approval["name"], approval["approval_id"]) == (
        "approval",
        "send_outreach",
        "ap-1",
    )


async def test_skipped_steps_and_nothing_outside_a_job(ops: list[tuple[str, Any]]) -> None:
    async with step("agent", "alone"):
        pass
    await _model(AIMessage("x")).ainvoke("hi")
    assert _steps(ops) == []

    async with job("goal_run", _spec()):
        skipped("agent", "match_saver", mission_id="m3", reason="an earlier step failed")
    assert _steps(ops)[1]["status"] == "skipped"


async def test_tools_are_steps_and_their_model_calls_sit_under_them(
    ops: list[tuple[str, Any]],
) -> None:
    async def lookup(query: str) -> str:
        await _model(AIMessage("inner answer")).ainvoke(query)
        return f"found {query}"

    async def broken(query: str) -> str:
        raise RuntimeError("down")

    async def propose_goal_change(title: str) -> str:
        return "Proposed."

    tools = [
        StructuredTool.from_function(coroutine=lookup, name="lookup", description="d"),
        StructuredTool.from_function(coroutine=broken, name="broken", description="d"),
        StructuredTool.from_function(
            coroutine=propose_goal_change, name="propose_goal_change", description="d"
        ),
    ]
    watch_tools(tools)
    async with job("chat_turn", _spec()):
        assert await tools[0].ainvoke({"query": "payments"}) == "found payments"
        with pytest.raises(RuntimeError):
            await tools[1].ainvoke({"query": "x"})
        await tools[2].ainvoke({"title": "New goal"})

    _, looked, failed, proposed = _steps(ops)
    closes = _closes(ops)
    assert (looked["kind"], looked["input"]) == ("tool", {"query": "payments"})
    assert closes[looked["id"]]["output"] == "found payments"
    assert _calls(ops)[0]["step_id"] == looked["id"]
    assert (closes[failed["id"]]["status"], closes[failed["id"]]["error"]) == (
        "failed",
        "RuntimeError",
    )
    assert proposed["kind"] == "approval"


async def test_a_model_key_read_saves_a_note_never_the_key(
    ops: list[tuple[str, Any]],
) -> None:
    async def sign(*, audience: str, scope: str) -> str:
        return "token"

    def answer(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"llm_key": "sk-user-secret"})

    client = ServiceClient(
        "http://api.test", "inroad-api", sign, transport=httpx.MockTransport(answer), timeout=1
    )
    async with job("chat_turn", _spec()):
        await client.request("GET", "/internal/v1/users/x/llm/agent_reader", scope="s")
    await client.aclose()

    data_call = _steps(ops)[1]
    assert (data_call["kind"], data_call["name"]) == (
        "data_call",
        "inroad-api GET /internal/v1/users/x/llm/agent_reader",
    )
    output = _closes(ops)[data_call["id"]]["output"]
    assert output["status"] == 200
    assert output["body"] == {"note": "model key fetched"}
    assert "sk-user-secret" not in repr(ops)


async def test_a_data_call_saves_what_it_sent_and_got_back_with_secrets_hidden(
    ops: list[tuple[str, Any]],
) -> None:
    async def sign(*, audience: str, scope: str) -> str:
        return "token"

    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/companies"):
            return httpx.Response(200, json={"items": [{"name": "Acme"}], "token": "t-secret"})
        return httpx.Response(200, json={"provider": "openai", "api_key": "sk-hidden-one"})

    client = ServiceClient(
        "http://api.test", "inroad-api", sign, transport=httpx.MockTransport(answer), timeout=1
    )
    async with job("chat_turn", _spec()):
        await client.request(
            "POST",
            "/internal/v1/companies",
            scope="s",
            json={"query": "fintech", "password": "p-secret"},
            params={"limit": 5},
        )
        await client.request("GET", "/internal/v1/settings", scope="s")
    await client.aclose()

    first, second = _steps(ops)[1:3]
    assert first["input"] == {
        "params": {"limit": 5},
        "body": {"query": "fintech", "password": "hidden"},
    }
    got = _closes(ops)[first["id"]]["output"]
    assert got["status"] == 200
    assert got["body"] == {"items": [{"name": "Acme"}], "token": "hidden"}
    # An answer carrying an api key keeps only a note, whatever path it came from.
    assert _closes(ops)[second["id"]]["output"]["body"] == {"note": "model key fetched"}
    assert not any(s in repr(ops) for s in ("t-secret", "p-secret", "sk-hidden-one"))


async def test_observed_job_maps_a_failed_result_and_never_blocks_the_call(
    ops: list[tuple[str, Any]],
) -> None:
    @observed_job(
        "goal_run",
        lambda a: JobSpec(user_id=a["user"]),
        result=lambda r: "plan_failed" if r == "failed" else None,
    )
    async def run(*, user: uuid.UUID) -> str:
        return "failed"

    @observed_job("goal_run", lambda a: JobSpec(user_id=a["missing"]))
    async def broken_describe(*, user: uuid.UUID) -> str:
        return "still ran"

    assert await run(user=USER) == "failed"
    assert await broken_describe(user=USER) == "still ran"
    (only,) = _steps(ops)
    assert _closes(ops)[only["id"]]["error"] == "plan_failed"


async def test_the_context_answer_is_kept_without_the_persons_name(
    ops: list[tuple[str, Any]],
) -> None:
    person = uuid.uuid4()

    async def sign(*, audience: str, scope: str) -> str:
        return "token"

    user = {"name": "Zoe Quill", "email": "zoe@example.com"}
    body = {"user": user, "profile": {"about": "Zoe Quill builds tools"}, "goals": []}
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=body))
    client = InroadApiClient("http://api.test", "inroad-api", sign, transport=transport, timeout=1)
    async with job("chat_turn", JobSpec(user_id=person)):
        pack = await InroadApi(client, None).context(person)
    await client.aclose()

    assert pack == {"profile": {"about": "Zoe Quill builds tools"}, "goals": []}
    data_call, top = _steps(ops)[1], _steps(ops)[0]
    output = _closes(ops)[data_call["id"]]["output"]
    assert output["body"]["profile"] == {"about": "[name] builds tools"}
    assert "Quill" not in str(output) and "zoe@example.com" not in str(output)
    assert _closes(ops)[top["id"]]["user_name"] == "Zoe Quill"  # taken out when it is sent


async def test_a_value_that_cannot_be_saved_never_breaks_the_work(
    ops: list[tuple[str, Any]],
) -> None:
    @observed_step("agent", "planner", output=lambda made: made["missing"])
    async def work() -> dict[str, int]:
        return {"missions": 2}

    async with job("goal_run", _spec()):
        assert await work() == {"missions": 2}
    (planner,) = _steps(ops)[1:]
    closed = _closes(ops)[planner["id"]]
    assert (closed["status"], closed["output"]) == ("done", None)


async def test_while_off_nothing_is_recorded_or_even_worked_out(
    ops: list[tuple[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "langsmith_enabled", False)

    def never() -> None:
        raise AssertionError("worked out while off")

    recorder = _recorder()
    async with job("goal_run", _spec()) as top, step("agent", "a", input=never) as inner:
        top.output = inner.output = never
        model = GenericFakeChatModel(messages=iter([AIMessage("ok")]), callbacks=[recorder])
        await model.ainvoke("hi")
    assert ops == [] and recorder._calls == {}
