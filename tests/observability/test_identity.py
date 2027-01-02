"""No text is recorded while the person's name is not known."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage

from app.core import deps
from app.observability.callback import ModelCallRecorder
from app.observability.context import annotate_job, current_job, remember_identity
from app.observability.private import NOT_KNOWN, without_contacts
from app.observability.recorder import JobSpec, job, observed_job, step
from app.observability.writer import writer
from app.runs import service as runs_service
from tests.observability.conftest import langsmith
from tests.observability.fake_langsmith import FakeLangSmith

__all__ = ["langsmith"]

RESUME = "Resume of Jane Probe, jane@probe.test"


async def _model_call(text: str = RESUME) -> None:
    model = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    "Tailored for Jane Probe",
                    usage_metadata={"input_tokens": 7, "output_tokens": 3, "total_tokens": 10},
                )
            ]
        ),
        callbacks=[ModelCallRecorder("openai", "gpt-4o-mini", "platform", "resume_tailor")],
    )
    await model.ainvoke([HumanMessage(text)])


async def _everything(fake: FakeLangSmith) -> str:
    await writer.flush()
    return json.dumps(list(fake.stored.values()), default=str)


async def _resume_work() -> None:
    annotate_job(goal_title="Jane Probe's next role")
    async with step("agent", "resume_tailor", input={"resume": RESUME}) as record:
        await _model_call()
        record.output = {"summary": "Rewrote Jane Probe's resume"}


async def test_a_job_that_never_learns_the_name_records_no_text(langsmith) -> None:
    spec = JobSpec(user_id=uuid.uuid4(), input={"role": "Jane Probe, engineer"})
    async with job("resume_tailor", spec) as top:
        await _resume_work()
        top.output = {"answer": "Done, Jane Probe"}
    sent = await _everything(langsmith)
    assert "Jane" not in sent and "jane@probe.test" not in sent
    assert NOT_KNOWN in sent
    # What is not text stays.
    assert '"input_tokens": 7' in sent and "gpt-4o-mini" in sent and '"status": "ok"' in sent


def _lookup(monkeypatch: pytest.MonkeyPatch, context: Any) -> None:
    async def aclose() -> None:
        pass

    monkeypatch.setattr(
        deps,
        "build_tools",
        lambda capability: SimpleNamespace(api=SimpleNamespace(context=context), aclose=aclose),
    )


@observed_job("resume_tailor", lambda a: JobSpec(user_id=a["user_id"]))
async def _tailor(user_id: uuid.UUID, capability: str | None) -> str:
    assert current_job.get() is not None
    await asyncio.sleep(0.05)  # the job's own work, while the name is looked up
    await _resume_work()
    return "done"


@pytest.mark.parametrize(
    ("user", "sent_text"),
    [
        ({"name": "Jane Probe", "email": "jane@probe.test"}, "Resume of [name], [email]"),
        # Looked up, and the account has no name: nothing to take out.
        ({"name": None, "email": None}, "Resume of Jane Probe"),
    ],
)
async def test_the_name_is_looked_up_with_the_jobs_capability(
    langsmith, monkeypatch, user, sent_text
) -> None:
    async def context(user_id: uuid.UUID) -> dict[str, Any]:
        remember_identity(user_id, user)
        return {}

    _lookup(monkeypatch, context)
    assert await _tailor(uuid.uuid4(), "cap") == "done"
    sent = await _everything(langsmith)
    assert sent_text in sent and NOT_KNOWN not in sent


@pytest.mark.parametrize("how", ["fails", "hangs"])
async def test_a_lookup_never_fails_or_delays_the_job(langsmith, monkeypatch, how) -> None:
    async def context(user_id: uuid.UUID) -> dict[str, Any]:
        if how == "hangs":
            await asyncio.sleep(3600)
        raise ConnectionError("down")

    _lookup(monkeypatch, context)
    started = time.perf_counter()
    assert await _tailor(uuid.uuid4(), "cap") == "done"
    assert time.perf_counter() - started < 2
    assert "Jane" not in await _everything(langsmith)


async def test_intake_and_calls_outside_a_job_record_no_text(langsmith) -> None:
    async with job("intake", JobSpec(user_id=None, input={"answer": "I am Jane Probe"})):
        await _model_call()
    await _model_call()
    sent = await _everything(langsmith)
    assert "Jane" not in sent and NOT_KNOWN in sent


@pytest.mark.parametrize(
    "text",
    [
        "0300 1234567",
        "0300-123-4567",
        "03001234567",
        "020 7946 0958",
        "(415) 555-0132",
        "415-555-0132",
        "+92 300 1234567",
    ],
)
def test_local_phone_numbers_are_taken_out(text: str) -> None:
    assert without_contacts(f"call {text}.") == "call [phone]."


@pytest.mark.parametrize(
    "text",
    [
        "2026-01-31 10:45",
        "31/01/2026",
        "01-02-2026",
        "0b7c1d2e-0300-4123-8567-012345678901",
        "id 12345678901234",
        "job-0300123456",
        "$1,234,567.00",
        "PKR 100 000 000",
        "0.0300123456",
        "120000 input tokens, 3500 output tokens",
        "order 4155550132",
        "0 1 2 3 4 5 6 7 8 9",
    ],
)
def test_other_numbers_stay(text: str) -> None:
    assert without_contacts(text) == text


@pytest.mark.parametrize("parent", [None, "chat-1"])
async def test_the_queued_run_names_its_chat_only_when_it_has_one(monkeypatch, parent) -> None:
    queued: dict[str, Any] = {}

    async def create_plan(db: Any, **fields: Any) -> Any:
        return SimpleNamespace(id=uuid.uuid4())

    async def enqueue_job(name: str, *args: Any, **kwargs: Any) -> None:
        queued.update(kwargs)

    async def commit() -> None:
        pass

    monkeypatch.setattr(runs_service.repository, "create_plan", create_plan)
    monkeypatch.setattr(runs_service, "chat_thread", lambda: parent)
    await runs_service.start(
        SimpleNamespace(commit=commit),  # type: ignore[arg-type]
        SimpleNamespace(enqueue_job=enqueue_job),  # type: ignore[arg-type]
        user_id=uuid.uuid4(),
        goal_id=uuid.uuid4(),
        run_id=None,
        trigger="manual",
        capability=None,
    )
    assert queued.get("parent_thread_id") == parent
    assert ("parent_thread_id" in queued) == bool(parent)
