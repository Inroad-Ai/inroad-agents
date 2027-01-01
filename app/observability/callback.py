"""LangChain callbacks. `ModelCallRecorder` is added to every model the
factory builds and saves one model call per call: the full messages sent,
the full answer, tokens, time and status. `ToolRecorder` is added to the tools
of the two tool loops and saves one step per tool call.

Both only read. They run inline (so they see the job's context variables) with
raise_error off, so a bug here is logged by LangChain and the call goes on.
Neither reads the model object or LangChain's `serialized` settings, which is
where an API key could be."""

from __future__ import annotations

import time
import uuid
from contextvars import Token
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import BaseMessage, ToolMessage, message_to_dict, messages_to_dict
from langchain_core.outputs import ChatGeneration, LLMResult

from app.llm.errors import key_rejected, rate_limited
from app.observability.context import StepRef, current_job, current_step, prompt_of
from app.observability.langsmith_write import active
from app.observability.pricing import cost_usd
from app.observability.private import (
    FILE_LEFT_OUT,
    PICTURE_LEFT_OUT,
    has_picture,
    reads_file,
    without_attachments,
)
from app.observability.recorder import OpenStep, close_child, open_child
from app.observability.writer import jsonable, writer

_CHARS_PER_TOKEN = 4


@dataclass
class _Call:
    row: dict[str, Any]
    started: float
    first_token: float | None = None
    input_chars: int = 0
    # The answer to a picture is what the picture says, so it is left out too.
    about_picture: bool = False


@dataclass
class _Tool:
    opened: OpenStep
    token: Token[StepRef | None]
    previous: StepRef | None
    reads_file: bool = False


def _texts(messages: list[BaseMessage]) -> list[str]:
    return [m.content for m in messages if isinstance(m.content, str)]


def call_status(error: BaseException) -> str:
    if rate_limited(error):
        return "rate_limited"
    if key_rejected(error):
        return "key_rejected"
    return "error"


def context_fields() -> dict[str, Any]:
    """The job and step a model call belongs to, read when the call starts."""
    job, step = current_job.get(), current_step.get()
    fields: dict[str, Any] = {
        "job_id": None,
        "job_kind": None,
        "step_id": step.id if step else None,
        "mission_id": step.mission_id if step else None,
        "agent": step.name if step else None,
        "user_id": None,
        "user_name": None,
        "user_email": None,
        "journey": None,
        "thread_kind": None,
        "thread_id": None,
        "parent_thread_id": None,
        "plan_id": None,
        "turn_id": None,
    }
    if job is not None:
        fields.update(
            job_id=job.id,
            job_kind=job.kind,
            user_id=job.user_id,
            user_name=job.user_name,
            user_email=job.user_email,
            journey=job.journey,
            thread_kind=job.thread_kind,
            thread_id=job.thread_id,
            parent_thread_id=job.parent_thread_id,
            plan_id=job.plan_id,
            turn_id=job.turn_id,
        )
    return fields


def blocked_call(status: str, *, role: str | None = None, provider: str | None = None) -> None:
    """A call that was never sent (no key set up, or the call budget is spent).
    No callback runs for it, so it is saved here."""
    writer.call(
        {
            "id": uuid.uuid4(),
            "created_at": datetime.now(UTC),
            **context_fields(),
            "role": role,
            "provider": provider,
            "model": None,
            "key_source": None,
            "prompt_name": None,
            "prompt_version": None,
            "input_tokens": None,
            "output_tokens": None,
            "cached_tokens": None,
            "reasoning_tokens": None,
            "tokens_estimated": False,
            "cost_usd": None,
            "latency_ms": 0,
            "ttft_ms": None,
            "status": status,
            "error_class": None,
            "input": None,
            "output": None,
            "tools": None,
        }
    )


class ModelCallRecorder(AsyncCallbackHandler):
    run_inline = True
    raise_error = False

    def __init__(self, provider: str, model: str, key_source: str, role: str | None) -> None:
        self.provider, self.model, self.key_source, self.role = provider, model, key_source, role
        self._calls: dict[uuid.UUID, _Call] = {}
        # Structured-output chains: their model call is saved when the chain
        # ends, so a reply that fails the schema is saved as invalid_output.
        self._chains: set[uuid.UUID] = set()
        self._held: dict[uuid.UUID, list[dict[str, Any]]] = {}

    async def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: uuid.UUID,
        parent_run_id: uuid.UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if not active():
            return
        sent = messages[0] if messages else []
        params = kwargs.get("invocation_params") or {}
        tools = params.get("tools")
        prompt_name, prompt_version = prompt_of(_texts(sent))
        messages_sent = jsonable(messages_to_dict(sent))
        self._calls[run_id] = _Call(
            row={
                "id": uuid.uuid4(),
                "created_at": datetime.now(UTC),
                **context_fields(),
                "role": self.role,
                "provider": self.provider,
                "model": self.model,
                "key_source": self.key_source,
                "prompt_name": prompt_name,
                "prompt_version": prompt_version,
                "input": without_attachments(messages_sent),
                "tools": jsonable(tools) if tools else None,
            },
            started=time.perf_counter(),
            input_chars=sum(len(t) for t in _texts(sent)),
            about_picture=has_picture(messages_sent),
        )

    async def on_llm_new_token(
        self, token: str | list[str | dict[str, Any]], *, run_id: uuid.UUID, **kwargs: Any
    ) -> None:
        call = self._calls.get(run_id)
        if call is not None and call.first_token is None:
            call.first_token = time.perf_counter()

    async def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: uuid.UUID,
        parent_run_id: uuid.UUID | None = None,
        **kwargs: Any,
    ) -> None:
        call = self._calls.pop(run_id, None)
        if call is None:
            return
        generation = response.generations[0][0] if response.generations else None
        message = generation.message if isinstance(generation, ChatGeneration) else None
        row = self._finish(call, "ok", None, message_to_dict(message) if message else None)
        row.update(_usage(message, response, call.input_chars, row["output"]))
        if call.about_picture and row["output"]:
            row["output"]["data"]["content"] = PICTURE_LEFT_OUT
        row["cost_usd"] = cost_usd(
            self.provider,
            self.model,
            self.key_source,
            input_tokens=row["input_tokens"],
            output_tokens=row["output_tokens"],
            cached_tokens=row["cached_tokens"],
        )
        if parent_run_id is not None and parent_run_id in self._chains:
            self._held.setdefault(parent_run_id, []).append(row)
        else:
            writer.call(row)

    async def on_llm_error(self, error: BaseException, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        call = self._calls.pop(run_id, None)
        if call is None:
            return
        row = self._finish(call, call_status(error), type(error).__name__, None)
        row.update(_no_usage())
        writer.call(row)

    async def on_chain_start(
        self,
        serialized: dict[str, Any] | None,
        inputs: Any,
        *,
        run_id: uuid.UUID,
        parent_run_id: uuid.UUID | None = None,
        **kwargs: Any,
    ) -> None:
        if parent_run_id is None or parent_run_id not in self._chains:
            self._chains.add(run_id)

    async def on_chain_end(self, outputs: Any, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        self._release(run_id, None)

    async def on_chain_error(
        self, error: BaseException, *, run_id: uuid.UUID, **kwargs: Any
    ) -> None:
        self._release(run_id, type(error).__name__)

    def _release(self, chain_id: uuid.UUID, error_class: str | None) -> None:
        self._chains.discard(chain_id)
        for row in self._held.pop(chain_id, []):
            if error_class is not None:
                row.update(status="invalid_output", error_class=error_class)
            writer.call(row)

    def _finish(
        self, call: _Call, status: str, error_class: str | None, output: Any
    ) -> dict[str, Any]:
        now = time.perf_counter()
        return {
            **call.row,
            "status": status,
            "error_class": error_class,
            "output": jsonable(output),
            "latency_ms": int((now - call.started) * 1000),
            "ttft_ms": int((call.first_token - call.started) * 1000)
            if call.first_token is not None
            else None,
        }


def _no_usage() -> dict[str, Any]:
    return {
        "input_tokens": None,
        "output_tokens": None,
        "cached_tokens": None,
        "reasoning_tokens": None,
        "tokens_estimated": False,
        "cost_usd": None,
    }


def _usage(
    message: BaseMessage | None, response: LLMResult, input_chars: int, output: Any
) -> dict[str, Any]:
    usage = getattr(message, "usage_metadata", None)
    if usage:
        cached = (usage.get("input_token_details") or {}).get("cache_read")
        reasoning = (usage.get("output_token_details") or {}).get("reasoning")
        return {
            "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens"),
            "cached_tokens": cached,
            "reasoning_tokens": reasoning,
            "tokens_estimated": False,
        }
    legacy = (response.llm_output or {}).get("token_usage") or {}
    if legacy.get("prompt_tokens") is not None:
        return {
            "input_tokens": legacy.get("prompt_tokens"),
            "output_tokens": legacy.get("completion_tokens"),
            "cached_tokens": None,
            "reasoning_tokens": None,
            "tokens_estimated": False,
        }
    # The provider sent no counts: estimate from the text, and say so.
    out_chars = len(str(output)) if output is not None else 0
    return {
        "input_tokens": input_chars // _CHARS_PER_TOKEN,
        "output_tokens": out_chars // _CHARS_PER_TOKEN,
        "cached_tokens": None,
        "reasoning_tokens": None,
        "tokens_estimated": True,
    }


class ToolRecorder(AsyncCallbackHandler):
    """One step per tool call. While a tool runs it is the current step, so a
    model call made inside the tool sits under it."""

    run_inline = True
    raise_error = False

    def __init__(self) -> None:
        self._tools: dict[uuid.UUID, _Tool] = {}

    async def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: uuid.UUID,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        name = str(kwargs.get("name") or (serialized or {}).get("name") or "tool")
        kind = "approval" if name.startswith("propose_") else "tool"
        opened = open_child(kind, name, input=inputs if inputs is not None else input_str)
        if opened is None:
            return
        previous = current_step.get()
        mission = previous.mission_id if previous else None
        token = current_step.set(StepRef(opened.id, name, mission))
        self._tools[run_id] = _Tool(opened, token, previous, reads_file(inputs))

    async def on_tool_end(self, output: Any, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        tool = self._end(run_id)
        if tool is not None:
            content = output.content if isinstance(output, ToolMessage) else output
            if tool.reads_file:
                content = FILE_LEFT_OUT
            close_child(tool.opened, output=content if isinstance(content, str) else str(content))

    async def on_tool_error(
        self, error: BaseException, *, run_id: uuid.UUID, **kwargs: Any
    ) -> None:
        tool = self._end(run_id)
        if tool is not None:
            close_child(tool.opened, error=type(error).__name__)

    def _end(self, run_id: uuid.UUID) -> _Tool | None:
        tool = self._tools.pop(run_id, None)
        if tool is None:
            return None
        try:
            current_step.reset(tool.token)
        except ValueError:
            # Ended in another context than it started in: put the parent back.
            current_step.set(tool.previous)
        return tool


def watch_tools(tools: Any) -> None:
    """Adds one ToolRecorder to each tool, once."""
    recorder = ToolRecorder()
    for tool in tools:
        existing = list(tool.callbacks or []) if isinstance(tool.callbacks, list) else []
        if not any(isinstance(c, ToolRecorder) for c in existing):
            tool.callbacks = [*existing, recorder]
