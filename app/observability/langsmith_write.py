"""Sends the whole record to LangSmith, the only place it is kept: jobs, agents, tools,
data calls, approvals, skipped steps and model calls. A row's id is its LangSmith run id,
so a job is one trace. repository.py turns the runs back into rows for the admin views.

Off unless LANGSMITH_ENABLED is set, and only in the environments listed in LANGSMITH_ENVS.
Before a run leaves, secret fields are hidden and the person's name, emails and phone
numbers are taken out (private.py); their user id stays, which is how the admin console
finds the name. While the name is not known it cannot be taken out, so the run keeps its
times, model, tokens, cost and status and a marker replaces its text.

Sending happens on one thread of our own and LangSmith's background threads. It never
runs on the event loop, and a failure is logged and never reaches the agent."""

from __future__ import annotations

import asyncio
import logging
import re
import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import lru_cache
from typing import Any, Literal

from langchain_core.messages import (
    AIMessage,
    SystemMessage,
    convert_to_openai_messages,
    message_to_dict,
    messages_from_dict,
    messages_to_dict,
)
from langsmith import Client

from app.core.logging import exception_fields
from app.core.settings import settings
from app.observability import redact
from app.observability.config import config
from app.observability.content import answer_text
from app.observability.context import identity_known, identity_of
from app.observability.private import NOT_KNOWN, without_contacts, without_person

logger = logging.getLogger(__name__)

HIDDEN = "hidden"
MAX_DEPTH = 20
MAX_PENDING = 10_000
MAX_OPEN = 20_000
FLUSH_SECONDS = 10.0
# Whole key names only, so token counts ("input_tokens", "token_usage") stay visible.
_SECRET = re.compile(
    r"(^|[_-])(api[_-]?key|secret|password|authorization|credentials?|cookie|"
    r"access[_-]token|refresh[_-]token|id[_-]token|token|capability|phone|phone[_-]?number)$",
    re.IGNORECASE,
)
# Our own error codes and exception class names, never a sentence.
_CODE = re.compile(r"[\w.]+(: [\w.]+)?")
RunType = Literal["chain", "tool", "llm"]
_RUN_TYPES: dict[str, RunType] = {"tool": "tool", "data_call": "tool", "approval": "tool"}
# LangSmith's names for our providers, which it uses to find a model's price.
LS_PROVIDERS = {"gemini": "google_genai", "claude": "anthropic"}
_META_FIELDS = (
    "job_id",
    "user_id",
    "journey",
    "thread_kind",
    "thread_id",
    "parent_thread_id",
    "plan_id",
    "turn_id",
    "goal_id",
    "goal_title",
    "mission_id",
    "approval_id",
)
_CALL_FIELDS = (
    "job_kind",
    "provider",
    "error_class",
    "agent",
    "role",
    "key_source",
    "prompt_name",
    "prompt_version",
    "input_tokens",
    "output_tokens",
    "cached_tokens",
    "reasoning_tokens",
    "tokens_estimated",
    "latency_ms",
    "ttft_ms",
)


def hide_secrets(value: Any, depth: int = 0) -> Any:
    """`value` with secret fields replaced at any depth, and the name and email of a
    `user` block. Text is not cut: a trace is only useful with the whole prompt and answer."""
    if depth > MAX_DEPTH:
        return HIDDEN
    if isinstance(value, dict):
        return {k: _hide_field(k, v, depth) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [hide_secrets(v, depth + 1) for v in value]
    return value


def _hide_field(key: Any, value: Any, depth: int) -> Any:
    if isinstance(key, str) and _SECRET.search(key):
        return HIDDEN
    safe = hide_secrets(value, depth + 1)
    if key == "user" and isinstance(safe, dict):
        return {k: HIDDEN if k in ("name", "email") and v else v for k, v in safe.items()}
    return safe


def _send_failed(exc: Exception) -> None:
    """LangSmith's own threads gave up on a batch: that part of the record is lost."""
    _warn("observability.langsmith_send_failed", exc)


def active() -> bool:
    if not config.langsmith_enabled:
        return False
    if settings.env not in config.langsmith_envs:
        _warn_off_here()
        return False
    return True


@lru_cache(maxsize=1)
def _warn_off_here() -> None:
    logger.warning(
        "observability.langsmith_off_here",
        extra={"extra_fields": {"env": settings.env, "allowed": config.langsmith_envs}},
    )


@lru_cache(maxsize=1)
def client() -> Client:
    return Client(
        api_key=config.langsmith_api_key.get_secret_value(),
        api_url=config.langsmith_endpoint or None,
        hide_inputs=hide_secrets,
        hide_outputs=hide_secrets,
        hide_metadata=hide_secrets,
        # A share of traces must never be dropped because of an environment variable.
        tracing_sampling_rate=1.0,
        tracing_error_callback=_send_failed,
    )


@dataclass
class _Run:
    """What LangSmith needs again when a step closes or gets a child."""

    trace_id: uuid.UUID
    parent_id: uuid.UUID | None
    order: str
    row: dict[str, Any]
    # The person's name is not known yet, so the input waits until the step closes.
    unnamed: bool = False
    answer: str = ""


class LangSmithWriter:
    """Sends each row as a LangSmith run, in the order the rows were made."""

    def __init__(self, get_client: Callable[[], Client] = client) -> None:
        self._get_client = get_client
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="langsmith-writer")
        self._runs: OrderedDict[uuid.UUID, _Run] = OrderedDict()
        self._lock = threading.Lock()
        self._pending = 0
        self.dropped = 0

    def open_step(self, row: dict[str, Any]) -> None:
        self._submit(self._open, row)

    def close_step(self, step_id: uuid.UUID, fields: dict[str, Any]) -> None:
        self._submit(self._close, step_id, fields)

    def call(self, row: dict[str, Any]) -> None:
        self._submit(self._call, row)

    async def flush(self) -> None:
        """Waits, for a limited time, until everything recorded so far is sent."""
        if not active():
            return
        try:
            async with asyncio.timeout(FLUSH_SECONDS):
                await asyncio.wrap_future(self._pool.submit(self._flush))
        except Exception as exc:  # noqa: BLE001 - the caller goes on without LangSmith
            _warn("observability.langsmith_flush_failed", exc)

    async def aclose(self) -> None:
        await self.flush()

    def _flush(self) -> None:
        self._get_client().flush(timeout=FLUSH_SECONDS)

    def _submit(self, send: Callable[..., None], *args: Any) -> None:
        if not active():
            return
        with self._lock:
            if self._pending >= MAX_PENDING:
                if self.dropped == 0:
                    logger.warning("observability.langsmith_queue_full")
                self.dropped += 1
                return
            self._pending += 1
        try:
            self._pool.submit(self._send, send, *args)
        except RuntimeError as exc:  # the interpreter is shutting down
            self._done()
            _warn("observability.langsmith_send_failed", exc)

    def _done(self) -> None:
        with self._lock:
            self._pending -= 1

    def _send(self, send: Callable[..., None], *args: Any) -> None:
        try:
            send(*args)
        except Exception as exc:  # noqa: BLE001 - observability must never break an agent
            _warn("observability.langsmith_send_failed", exc)
        finally:
            self._done()

    def _place(self, run_id: uuid.UUID, parent_id: uuid.UUID | None, row: dict[str, Any]) -> _Run:
        """Where a run sits in its trace. LangSmith sorts by start time and id."""
        started: datetime = row.get("started_at") or row["created_at"]
        order = started.strftime("%Y%m%dT%H%M%S%fZ") + str(run_id)
        parent = self._runs.get(parent_id) if parent_id else None
        if parent is None:
            return _Run(trace_id=run_id, parent_id=None, order=order, row=row)
        return _Run(
            trace_id=parent.trace_id, parent_id=parent_id, order=f"{parent.order}.{order}", row=row
        )

    def _open(self, row: dict[str, Any]) -> None:
        run = self._place(row["id"], row["parent_id"], row)
        run.unnamed = not row["ended_at"] and not _may_send(row)
        shown = _withheld(row)
        self._runs[row["id"]] = run
        while len(self._runs) > MAX_OPEN:
            self._runs.popitem(last=False)
        ended = {"end_time": row["ended_at"], "outputs": {}} if row["ended_at"] else {}
        self._create(
            run,
            row["id"],
            name=_step_name(row),
            run_type=_RUN_TYPES.get(row["kind"], "chain"),
            inputs={} if run.unnamed else _clean(row, _as_dict(shown["input"], "input")),
            metadata=_step_metadata(shown),
            tags=[row["kind"]] + (["skipped"] if row["status"] == "skipped" else []),
            start_time=row["started_at"],
            **ended,
        )

    def _close(self, step_id: uuid.UUID, fields: dict[str, Any]) -> None:
        run = self._runs.get(step_id)
        if run is None:
            logger.warning("observability.langsmith_step_lost")
            return
        run.row = {**run.row, **fields}
        if fields["output"] is None and run.answer:
            # A chat turn returns nothing: what it told the person is its last answer,
            # which is also what the admin console shows.
            run.row["output"] = {"answer": run.answer}
        shown = _withheld(run.row)
        self._get_client().update_run(
            step_id,
            trace_id=run.trace_id,
            parent_run_id=run.parent_id,
            dotted_order=run.order,
            session_name=config.langsmith_project,
            name=_step_name(run.row),
            run_type=_RUN_TYPES.get(run.row["kind"], "chain"),
            start_time=run.row["started_at"],
            end_time=fields["ended_at"],
            **self._input_that_waited(run),
            outputs=_clean(run.row, _as_dict(shown["output"], "output")),
            error=shown["error"],
            extra={"metadata": _clean_metadata(run.row, _step_metadata(shown))},
        )

    def _input_that_waited(self, run: _Run) -> dict[str, Any]:
        if not run.unnamed:
            return {}
        return {"inputs": _clean(run.row, _as_dict(_withheld(run.row)["input"], "input"))}

    def _call(self, row: dict[str, Any]) -> None:
        run = self._place(row["id"], row["step_id"], row)
        row = _withheld_call(row)
        failed = row["status"] != "ok"
        if not failed:
            self._remember_answer(run, row)
        metadata = _call_metadata(row)
        first = row["ttft_ms"]
        self._create(
            run,
            row["id"],
            name=row["model"] or "blocked model call",
            run_type="llm",
            inputs=_clean(row, {"messages": _openai_messages(row["input"])}),
            outputs=_clean(row, _openai_answer(row["output"])),
            metadata=metadata,
            tags=["model_call"],
            start_time=row["created_at"],
            end_time=row["created_at"] + timedelta(milliseconds=row["latency_ms"] or 0),
            error=_call_error(row) if failed else None,
            events=[
                {"name": "new_token", "time": row["created_at"] + timedelta(milliseconds=first)}
            ]
            if first is not None
            else None,
            tools=row["tools"],
        )

    def _remember_answer(self, run: _Run, row: dict[str, Any]) -> None:
        top = self._runs.get(run.trace_id)
        if top is not None and top.row.get("thread_kind") == "chat":
            message = (row["output"] or {}).get("data") or {}
            # A reply that only asks for a tool is not an answer.
            top.answer = "" if message.get("tool_calls") else answer_text(row["output"])

    def _create(
        self,
        run: _Run,
        run_id: uuid.UUID,
        *,
        metadata: dict[str, Any],
        name: str,
        inputs: dict[str, Any],
        run_type: RunType,
        tools: Any = None,
        **fields: Any,
    ) -> None:
        extra: dict[str, Any] = {"metadata": _clean_metadata(run.row, metadata)}
        if tools:
            extra["invocation_params"] = {"tools": tools}
        self._get_client().create_run(
            name,
            inputs,
            run_type,
            project_name=config.langsmith_project,
            id=run_id,
            trace_id=run.trace_id,
            parent_run_id=run.parent_id,
            dotted_order=run.order,
            extra=extra,
            **{k: v for k, v in fields.items() if v is not None},
        )


def _warn(event: str, exc: BaseException) -> None:
    logger.warning(event, extra={"extra_fields": exception_fields(exc)})


def _as_dict(value: Any, key: str) -> dict[str, Any]:
    if value is None:
        return {}
    return value if isinstance(value, dict) else {key: value}


def _names(row: dict[str, Any]) -> tuple[str | None, str | None]:
    name, email = identity_of(row.get("user_id"))
    return row.get("user_name") or name, row.get("user_email") or email


def _may_send(row: dict[str, Any]) -> bool:
    """Whether the row's text may leave: only once we know what name to take out of it."""
    user_id = row.get("user_id")
    if user_id is None:
        # Intake and calls outside a job say nothing of who. Only eval people are made up.
        return row.get("job_kind") == "planner_eval"
    return bool(row.get("user_name") or row.get("user_email")) or identity_known(user_id)


def _withheld(row: dict[str, Any]) -> dict[str, Any]:
    """A step's row as it may be sent."""
    if _may_send(row):
        return row
    out = dict(row)
    for side in ("input", "output"):
        if out.get(side) is not None:
            out[side] = {"left_out": NOT_KNOWN}
    if out.get("goal_title"):
        out["goal_title"] = NOT_KNOWN
    out["meta"] = None
    if out.get("error") and not _CODE.fullmatch(out["error"]):
        out["error"] = NOT_KNOWN
    return out


def _withheld_call(row: dict[str, Any]) -> dict[str, Any]:
    """A model call's row as it may be sent."""
    if _may_send(row):
        return row
    return {
        **row,
        "input": messages_to_dict([SystemMessage(NOT_KNOWN)]) if row["input"] else None,
        "output": message_to_dict(AIMessage(NOT_KNOWN)) if row["output"] else None,
        "tools": None,
    }


def _clean(row: dict[str, Any], value: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = without_contacts(without_person(value, *_names(row)))
    return cleaned


def _clean_metadata(row: dict[str, Any], metadata: dict[str, Any]) -> dict[str, Any]:
    """Only the parts that hold text: our own ids and labels must never be changed, even
    for a person called "Chat"."""
    text: dict[str, Any] = {
        k: metadata[k] for k in ("goal_title", "step", "meta", "answer") if k in metadata
    }
    return {**metadata, **_clean(row, text)}


def _ids(row: dict[str, Any]) -> dict[str, Any]:
    return {k: str(row[k]) for k in _META_FIELDS if row.get(k)}


def _step_name(row: dict[str, Any]) -> str:
    """A data call gets the plain name the admin console shows, so the same call groups
    together; its full address, which holds ids, stays in the metadata."""
    if row["kind"] != "data_call":
        return str(row["name"])
    return f"{redact.label(row['name'])} ({row['name'].split(' ', 1)[0]})"


def _common(row: dict[str, Any]) -> dict[str, Any]:
    return {
        **_ids(row),
        "status": row["status"],
        # The judge reads only turns whose person was known, so could be taken out.
        "person_hidden": bool(_names(row)[0]),
    }


def _step_metadata(row: dict[str, Any]) -> dict[str, Any]:
    metadata = {**_common(row), "kind": row["kind"], "step": row["name"]}
    # Which sides were a plain value, so the reader gives back what was recorded.
    plain = [k for k in ("input", "output") if row[k] is not None and not isinstance(row[k], dict)]
    metadata["plain"] = ",".join(plain) or "none"
    if row.get("meta"):
        metadata["meta"] = row["meta"]
    if row["latency_ms"] is not None:
        metadata["latency_ms"] = row["latency_ms"]
    return metadata


def _call_metadata(row: dict[str, Any]) -> dict[str, Any]:
    metadata = {**_common(row), "kind": "model_call"}
    metadata |= {k: row[k] for k in _CALL_FIELDS if row.get(k) is not None}
    if row["model"]:
        metadata["ls_model_name"] = row["model"]
        metadata["ls_model_type"] = "chat"
    if row["provider"]:
        metadata["ls_provider"] = LS_PROVIDERS.get(row["provider"], row["provider"])
    if row["input_tokens"] is not None or row["output_tokens"] is not None:
        metadata["usage_metadata"] = _usage(row)
    if row["cost_usd"] is not None:
        metadata["cost_usd"] = str(row["cost_usd"])
    # What LangSmith's message format has no place for.
    data = (row["output"] or {}).get("data") or {}
    answer = {k: data[k] for k in ("response_metadata", "invalid_tool_calls") if data.get(k)}
    if answer:
        metadata["answer"] = answer
    return metadata


def _usage(row: dict[str, Any]) -> dict[str, Any]:
    sent, got = row["input_tokens"] or 0, row["output_tokens"] or 0
    usage: dict[str, Any] = {"input_tokens": sent, "output_tokens": got, "total_tokens": sent + got}
    if row["cached_tokens"]:
        usage["input_token_details"] = {"cache_read": row["cached_tokens"]}
    if row["reasoning_tokens"]:
        usage["output_token_details"] = {"reasoning": row["reasoning_tokens"]}
    if row["cost_usd"] is not None:
        usage["total_cost"] = float(row["cost_usd"])
    return usage


def _call_error(row: dict[str, Any]) -> str:
    return ": ".join(part for part in (row["status"], row["error_class"]) if part)


def _openai_messages(saved: Any) -> Any:
    """Saved messages in the shape LangSmith draws as a chat; as saved if that fails."""
    if not saved:
        return []
    try:
        return convert_to_openai_messages(messages_from_dict(saved))
    except Exception:  # noqa: BLE001 - an unknown shape is still worth keeping
        return saved


def _openai_answer(saved: Any) -> dict[str, Any]:
    if not saved:
        return {}
    (answer,) = _openai_messages([saved])
    return _as_dict(answer, "output")
