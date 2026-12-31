"""What a research session finds is shown before it ends: the first pages are read side by
side and reported one by one, and a pressed next step starts without planning."""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import replace
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.agents.session import agent as session
from app.catalog.base import MissionContext, MissionResult
from app.executor.budget import RunBudget
from app.runs import repository, service
from app.streaming.events import ResultsFound
from tests.runtime.test_journey_runs import _Api, _goal, _tools
from tests.runtime.test_research_session import _call, _ctx

PEOPLE = {
    "https://a.example/ana": "Ana Climate",
    "https://b.example/bo": "Bo Solar",
    "https://c.example/cy": "Cy Wind",
}


def _text(name: str) -> str:
    return f"{name} founded Volt Grid in Berlin."


def _person(name: str, url: str) -> dict[str, Any]:
    return {
        "kind": "person",
        "name": name,
        "org": "Volt Grid",
        "why": "Builds batteries",
        "quote": f"{name} founded Volt Grid",
        "url": url,
    }


class _Reader(BaseChatModel):
    """Reports the person each page names, then ends the session."""

    seen: list[list[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "reader"

    def bind_tools(self, tools: Any, **kwargs: Any) -> _Reader:  # type: ignore[override]
        return self

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        self.seen.append(list(messages))
        last = str(messages[-1].content)
        found = [_person(n, u) for u, n in PEOPLE.items() if last.startswith(f"PAGE {u}")]
        reply = _call("report", {"findings": found, "done": True}, f"c{len(self.seen)}")
        return ChatResult(generations=[ChatGeneration(message=reply)])


def _watched(
    monkeypatch: pytest.MonkeyPatch, budget: RunBudget | None = None
) -> tuple[MissionContext, Any, list[list[str]], _Reader]:
    ctx, web, _ = _ctx("meet_people", budget)
    reader = _Reader(seen=[])
    shown: list[list[str]] = []

    async def search(query: str, max_results: int = 8) -> dict[str, Any]:
        web.searches.append(query)
        return {"results": [{"url": u, "title": n} for u, n in PEOPLE.items()]}

    async def read(url: str) -> dict[str, Any]:
        web.reads.append(url)
        return {"url": url, "title": "", "text": _text(PEOPLE[url]), "outcome": "read"}

    async def on_found(items: list[dict[str, Any]]) -> None:
        shown.append([i["name"] for i in items])

    async def model(c: MissionContext) -> _Reader:
        return reader

    monkeypatch.setattr(web, "web_search", search)
    monkeypatch.setattr(web, "read_page", read)
    ctx.on_found = on_found
    monkeypatch.setattr(session, "_model", model)
    return ctx, web, shown, reader


async def test_each_page_shows_its_people_without_waiting_for_the_slowest(monkeypatch):
    ctx, web, shown, _ = _watched(monkeypatch)
    slow = asyncio.Event()
    read = web.read_page

    async def held(url: str) -> dict[str, Any]:
        if url.endswith("/cy"):
            await slow.wait()
        return await read(url)

    web.read_page = held
    run = asyncio.create_task(
        session.AGENT.run(ctx, session.Brief(objective="Find climate founders"), [])
    )
    for _ in range(200):
        if len(shown) == 2:
            break
        await asyncio.sleep(0.005)

    # Two are on screen while the third page is still being read.
    assert sorted(n for names in shown for n in names) == ["Ana Climate", "Bo Solar"]
    assert not run.done()
    slow.set()
    result = await run
    assert [i["name"] for i in result.items if i["name"] == "Cy Wind"] == ["Cy Wind"]
    assert len(web.searches) == 1


async def test_a_page_that_never_answers_costs_only_itself(monkeypatch):
    monkeypatch.setattr(session, "OPENING_READ_SECONDS", 0.05)
    ctx, web, shown, reader = _watched(monkeypatch)
    read = web.read_page

    async def stuck(url: str) -> dict[str, Any]:
        if url.endswith("/bo"):
            await asyncio.Event().wait()
        return await read(url)

    web.read_page = stuck
    result = await session.AGENT.run(ctx, session.Brief(objective="Find climate founders"), [])

    assert sorted(i["name"] for i in result.items) == ["Ana Climate", "Cy Wind"]
    # The model is told what was read and what was reported, so it repeats neither.
    told = str(reader.seen[-1][-1].content)
    assert "- https://a.example/ana" in told and "- Ana Climate" in told
    assert "- https://b.example/bo" not in told


async def test_only_what_is_on_the_page_is_shown_and_only_once(monkeypatch):
    ctx, _, shown, _ = _watched(monkeypatch)
    one = session._Session(ctx)
    one.pages["https://a.example/ana"] = _text("Ana Climate")
    ana = _person("Ana Climate", "https://a.example/ana")

    await one.report([ana, {**ana, "name": "Made Up", "quote": "Made Up founded it"}], done=False)
    await one.report([{**ana, "why": "Said again"}], done=True)

    assert shown == [["Ana Climate"]]


async def test_without_a_search_the_model_works_as_before(monkeypatch):
    ctx, web, shown, reader = _watched(monkeypatch, RunBudget(searches=0))

    await session.AGENT.run(ctx, session.Brief(objective="Find climate founders"), [])

    assert web.reads == [] and shown == []
    assert len(reader.seen) == 1 and len(reader.seen[0]) == 2


async def _started(db_session, log, monkeypatch, trigger: str, request: str | None):
    user, goal_id = uuid.uuid4(), uuid.uuid4()
    planned: list[str] = []
    api = _Api(_goal("meet_people", goal_id, who="founders"))
    _tools(monkeypatch, api)
    monkeypatch.setattr(service.settings, "research_sessions_enabled", True)

    async def make_plan(*args: Any, **kwargs: Any) -> Any:
        planned.append("plan")
        raise AssertionError("a pressed step is not planned")

    async def nothing(*args: Any, **kwargs: Any) -> list[Any]:
        return []

    async def research(ctx: MissionContext, brief: Any, inputs: Any) -> Any:
        assert ctx.on_found is not None
        await ctx.on_found([_person("Ana Climate", "https://a.example/ana")])
        found = await service.findings(
            db_session,
            user_id=user,
            goal_id=goal_id,
            so_far=service.found_so_far(
                "running", await log.read_after(service.stream_key(plan.id), 0)
            ),
        )
        during.append([f["name"] for f in found])
        return MissionResult(
            items=[_person(n, u) for u, n in PEOPLE.items()], summary="3", extra={"people": 3}
        )

    during: list[list[str]] = []
    monkeypatch.setattr(service, "make_plan", make_plan)
    monkeypatch.setattr(service.sessions, "propose", nothing)
    monkeypatch.setattr(service, "_next_steps", nothing)
    monkeypatch.setitem(service.CATALOG, "research_session", replace(session.AGENT, run=research))
    plan = await repository.create_plan(
        db_session,
        user_id=user,
        goal_id=goal_id,
        api_run_id=None,
        trigger=trigger,
        goal_intent_version=None,
    )
    await db_session.commit()
    status = await service.execute(db_session, log, plan_id=plan.id, user_id=user, request=request)
    return status, plan, during, planned, user, goal_id


async def test_a_pressed_step_is_researched_at_once_and_shown_while_it_runs(
    db_session, log, monkeypatch
):
    status, plan, during, planned, user, goal_id = await _started(
        db_session, log, monkeypatch, "suggestion", "Find ClimateLaunchpad participants"
    )

    assert status == "completed" and planned == []
    assert during == [["Ana Climate"]]
    events = await log.read_after(service.stream_key(plan.id), 0)
    assert events[-1].summary == "Found 3 people."
    after = await service.findings(db_session, user_id=user, goal_id=goal_id)
    assert [f["name"] for f in after] == list(PEOPLE.values())


def test_a_run_that_failed_keeps_what_it_had_shown_and_a_finished_one_reads_its_own():
    events = [ResultsFound(mission_id="m1", items=[{"name": "Ana"}])]

    assert service.found_so_far("running", events) == [{"name": "Ana"}]
    assert service.found_so_far("failed", events) == [{"name": "Ana"}]
    assert service.found_so_far("completed", events) == []
    assert service.found_so_far("cancelled", events) == []
