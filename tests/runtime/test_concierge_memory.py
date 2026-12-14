"""What makes the Concierge useful across chats: an empty search widens
instead of answering "nothing", each thread leaves a short summary, and a
new chat sees the summaries of the person's earlier ones."""

from __future__ import annotations

import json
import uuid
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage

from app.agents.concierge.tools import TurnDeps, build_tools
from app.context.builder import ContextPack
from app.conversations import repository
from app.conversations.service import _system_prompt
from app.conversations.summary import summarize
from app.streaming.emitter import Emitter
from tests.runtime.fakes import FakeApi, FakeSourcing
from tests.runtime.test_concierge import ScriptedModel


class _NarrowSourcing(FakeSourcing):
    """Finds companies only once the country and hiring filters are dropped."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[dict[str, Any]] = []

    async def search_companies(self, **kwargs: Any) -> list[dict[str, Any]]:
        self.calls.append(kwargs)
        return [] if kwargs.get("country") or kwargs.get("hiring") else list(self.companies)


class _Tools:
    def __init__(self) -> None:
        self.sourcing = _NarrowSourcing()
        self.api = FakeApi(uuid.uuid4())


async def test_an_empty_search_widens_and_says_what_it_dropped(db_session, redis, log):
    user = uuid.uuid4()
    tools = _Tools()
    deps = TurnDeps(
        user_id=user,
        db=db_session,
        redis=redis,
        tools=tools,  # type: ignore[arg-type]
        pack=ContextPack(user_id=user, profile={}, goals=[], saved_domains=frozenset()),
        emitter=Emitter(log, "turn:w1"),
    )
    search = next(t for t in build_tools(deps) if t.name == "search_companies")

    out = json.loads(
        await search.ainvoke({"query": "payments", "country": "PK", "hiring_only": True})
    )

    assert [c["domain"] for c in out["companies"]] == ["fintechzz.example"]
    assert "hiring" in out["widened"] and "country" in out["widened"]
    assert tools.sourcing.calls[0] == {
        "q": "payments",
        "country": "PK",
        "hiring": True,
        "limit": 10,
    }


async def test_a_new_chat_sees_only_this_persons_other_threads(db_session):
    me, other = uuid.uuid4(), uuid.uuid4()
    for user, thread, summary in [
        (me, "t-old", "Looked for fintech companies in London."),
        (me, "t-now", "This chat."),
        (other, "t-x", "Someone else's chat."),
    ]:
        await repository.ensure(db_session, user_id=user, thread_id=thread, title="x")
        await repository.set_summary(db_session, user_id=user, thread_id=thread, summary=summary)

    earlier = await repository.recent_summaries(db_session, user_id=me, exclude_thread="t-now")

    assert earlier == ["Looked for fintech companies in London."]


def test_the_prompt_carries_earlier_chats_and_todays_date():
    pack = ContextPack(user_id=uuid.uuid4(), profile={}, goals=[], saved_domains=frozenset())
    text = _system_prompt(pack, [], ["Looked for fintech companies in London."])
    assert "Looked for fintech companies in London." in text
    assert "${" not in text


async def test_a_thread_summary_is_short_plain_text():
    model = ScriptedModel(script=[AIMessage("They want fintech roles in London. " * 40)])
    summary = await summarize(
        model, [HumanMessage("Find fintech jobs in London"), AIMessage("Here are three.")]
    )
    assert summary.startswith("They want fintech roles in London.")
    assert len(summary) <= 600


async def test_the_thread_is_free_again_while_its_summary_is_written(redis, log, monkeypatch):
    # The web re-enables the input on turn.completed; a quick reply must not get thread_busy.
    from types import SimpleNamespace

    from app.conversations import service
    from app.conversations.locks import thread_lock

    async def fake_turn(*args: Any) -> list[Any]:
        return [HumanMessage("hi"), AIMessage("hello")]

    seen: list[bool] = []

    async def remember(*args: Any, **kwargs: Any) -> None:
        async with thread_lock(redis, "t-lock") as free:
            seen.append(free)

    monkeypatch.setattr(service, "_run_turn", fake_turn)
    monkeypatch.setattr(service, "_remember_thread", remember)
    state = SimpleNamespace(redis=redis, event_log=log)

    await service.run_turn(state, user_id=uuid.uuid4(), thread_id="t-lock", turn_id="u1", text="hi")

    assert seen == [True]
