"""The person view: people, their goals, each goal's threads and each thread's
turns, built from saved jobs and read back through /v1/observability."""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any

from app.observability import threads
from app.observability.context import annotate_job, remember_identity
from app.observability.recorder import JobSpec, job, step
from app.observability.writer import writer
from tests.observability.conftest import READ
from tests.observability.fake_langsmith import FakeLangSmith
from tests.observability.test_routes import _model, _reply


async def _chat_turn(
    user_id: uuid.UUID, thread_id: str, text: str, goal_id: uuid.UUID | None = None
) -> None:
    turn = str(uuid.uuid4())
    async with job(
        "chat_turn",
        JobSpec(
            user_id=user_id,
            thread_kind="chat",
            thread_id=thread_id,
            turn_id=turn,
            input={"text": text, "goal_id": goal_id},
            goal_id=goal_id,
        ),
    ):
        annotate_job(goal_title="Find fintech roles" if goal_id else None)
        async with step("agent", "concierge"):
            await _model(_reply("Here are three companies.", 100, 20)).ainvoke(text)
            async with step(
                "data_call",
                "inroad-sourcing POST /v1/companies/search",
                input={"body": {"query": text}},
            ) as call:
                call.output = {"status": 200, "bytes": 40, "body": {"items": [{"name": "Acme"}]}}
        # The summary after a turn joins that turn.
        async with job("chat_summary", JobSpec(user_id=user_id, thread_id=thread_id)):
            pass


async def _goal_run(
    user_id: uuid.UUID, goal_id: uuid.UUID, parent: str | None, fail: bool = False
) -> None:
    async with job(
        "goal_run",
        JobSpec(
            user_id=user_id,
            thread_kind="plan",
            thread_id=str(uuid.uuid4()),
            input={"request": None},
            parent_thread_id=parent,
        ),
    ) as handle:
        annotate_job(journey="job_search", goal_id=goal_id, goal_title="Find fintech roles")
        async with step("agent", "planner") as planner:
            if fail:
                planner.failed = "plan_invalid"
        handle.output = "failed" if fail else "done"
        handle.failed = "plan_failed" if fail else None


async def test_person_goals_threads_and_turns(api_client: Any, langsmith: FakeLangSmith) -> None:
    person, goal = uuid.uuid4(), uuid.uuid4()
    remember_identity(person, {"name": "Thread Person", "email": "thread.person@example.com"})
    chat = f"chat-{uuid.uuid4()}"
    await _chat_turn(person, chat, "Find payments companies hiring in Berlin")
    await _chat_turn(person, chat, "Start a search for my goal")
    await _goal_run(person, goal, parent=chat)
    await _goal_run(person, goal, parent=None, fail=True)
    loose = f"chat-{uuid.uuid4()}"
    await _chat_turn(person, loose, "What can you do?")
    await writer.flush()

    people = (await api_client.get("/v1/observability/people", headers=READ)).json()
    (found,) = people["items"]
    assert (found["user_id"], found["user_email"]) == (str(person), None)
    assert (found["goals"], found["threads"], found["failed_runs"]) == (1, 4, 1)

    goals = (await api_client.get(f"/v1/observability/users/{person}/goals", headers=READ)).json()
    by_goal = {g["goal_id"]: g for g in goals["goals"]}
    assert by_goal[str(goal)]["title"] == "Find fintech roles"
    assert by_goal[str(goal)]["journey"] == "job_search"
    # The chat that started a run belongs to that run's goal.
    assert (by_goal[str(goal)]["threads"], by_goal[str(goal)]["failed_turns"]) == (3, 1)
    assert by_goal[None]["threads"] == 1

    listed = (
        await api_client.get(
            f"/v1/observability/threads?user_id={person}&goal_id={goal}", headers=READ
        )
    ).json()["items"]
    titles = {t["title"] for t in listed}
    assert "Find payments companies hiring in Berlin" in titles
    assert "Goal run: Find fintech roles" in titles
    child = next(t for t in listed if t["parent_thread_id"] == chat)
    assert child["thread_kind"] == "plan"

    no_goal = (
        await api_client.get(
            f"/v1/observability/threads?user_id={person}&no_goal=true", headers=READ
        )
    ).json()["items"]
    assert [t["title"] for t in no_goal] == ["What can you do?"]

    detail = (
        await api_client.get(f"/v1/observability/threads/{chat}?user_id={person}", headers=READ)
    ).json()
    assert detail["thread"]["turns"] == 2
    assert [c["thread_id"] for c in detail["children"]] == [child["thread_id"]]
    first, second = detail["turns"]
    assert first["asked"] == "Find payments companies hiring in Berlin"
    assert first["answer"] == "Here are three companies."
    assert [r["kind"] for r in first["runs"]] == ["chat_turn", "chat_summary"]
    assert first["runs"][0]["agents"][0]["name"] == "concierge"
    data_call = first["runs"][0]["agents"][1]
    assert (data_call["label"], data_call["summary"]) == ("Send companies search", "1 result")
    assert data_call["input"] == {"body": {"query": "Find payments companies hiring in Berlin"}}
    assert data_call["output"]["body"] == {"items": [{"name": "Acme"}]}
    assert first["runs"][0]["agents"][0]["input"] is None
    tree = (
        await api_client.get(f"/v1/observability/runs/{first['runs'][0]['job_id']}", headers=READ)
    ).json()
    (node,) = [n for n in tree["steps"][0]["children"] if n["kind"] == "data_call"]
    assert (node["label"], node["summary"]) == ("Send companies search", "1 result")
    assert first["runs"][0]["calls"][0]["input_tokens"] == 100
    assert second["asked"] == "Start a search for my goal"

    run = (
        await api_client.get(
            f"/v1/observability/threads/{child['thread_id']}?user_id={person}", headers=READ
        )
    ).json()
    assert run["parent"]["thread_id"] == chat
    assert run["turns"][0]["runs"][0]["agents"][0]["name"] == "planner"


async def test_an_old_summary_without_a_turn_joins_the_turn_before(
    api_client: Any, langsmith: FakeLangSmith
) -> None:
    person = uuid.uuid4()
    chat = f"chat-{uuid.uuid4()}"
    await _chat_turn(person, chat, "Hello there")
    async with job("chat_summary", JobSpec(user_id=person, thread_id=chat)):
        pass
    await writer.flush()

    detail = (
        await api_client.get(f"/v1/observability/threads/{chat}?user_id={person}", headers=READ)
    ).json()
    (turn,) = detail["turns"]
    assert [r["kind"] for r in turn["runs"]] == ["chat_turn", "chat_summary", "chat_summary"]


async def test_a_thread_is_read_only_for_its_person(
    api_client: Any, langsmith: FakeLangSmith
) -> None:
    person = uuid.uuid4()
    chat = f"chat-{uuid.uuid4()}"
    await _chat_turn(person, chat, "Hello there")
    await writer.flush()

    other = await api_client.get(
        f"/v1/observability/threads/{chat}?user_id={uuid.uuid4()}", headers=READ
    )
    assert other.status_code == 404
    bad = await api_client.get(
        f"/v1/observability/threads/job:nonsense?user_id={person}", headers=READ
    )
    assert bad.status_code == 404
    unscoped = await api_client.get("/v1/observability/people", headers={})
    assert unscoped.status_code in (401, 403)


def test_an_approval_joins_the_turn_that_asked_for_it() -> None:
    def job_of(name: str, turn: str | None, status: str = "done") -> SimpleNamespace:
        return SimpleNamespace(id=uuid.uuid4(), name=name, turn_id=turn, status=status)

    first, press, second = (
        job_of("chat_turn", "t1"),
        job_of("approval_decided", "t2"),
        job_of("chat_turn", "t3"),
    )
    late, old = job_of("chat_summary", "t1"), job_of("chat_summary", None)
    turns = threads._turns([first, press, second, late, old])
    assert turns == {"t1": [first, press, late, old], "t3": [second]}
    assert list(threads._turns([press])) == ["t2"]  # nothing before it to join
