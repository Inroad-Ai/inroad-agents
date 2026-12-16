"""The Watcher: each day's review also looks for news about the companies a
person is working on, here funding rounds from our data, and tells them once
in the review thread. A round already told is never repeated."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from app.conversations import repository as conversations_repository
from app.reviews import service, watcher
from tests.runtime.test_daily_review import _Api, _Arq, _goal


class _Sourcing:
    def __init__(self, rounds: list[dict[str, Any]]) -> None:
        self.rounds = rounds

    async def funding_rounds(self, *, limit=100):
        return self.rounds


ROUND = {
    "round_id": "r1",
    "domain": "acme.example",
    "company_name": "Acme",
    "stage": "Series A",
    "amount_usd": 12000000,
    "announced_on": "2026-12-10",
    "sources": [{"url": "https://news.example/acme", "title": "Acme raises"}],
}


async def test_news_about_a_tracked_company_is_told_once(db_session, redis):
    user = uuid.uuid4()
    goal = _goal("Backend job", 1)
    api = _Api([goal])
    api.saved = [
        {"domain": "acme.example", "name": "Acme", "stage": "researched", "goal_id": goal["id"]},
        {"domain": "other.example", "name": "Other", "stage": "researched", "goal_id": goal["id"]},
    ]
    sourcing = _Sourcing([ROUND, {**ROUND, "round_id": "r2", "domain": "stranger.example"}])

    async def write(**kwargs: Any) -> Any:
        raise AssertionError("no messages are written for news")

    await service.review(
        db_session,
        _Arq(),
        api,
        user_id=user,
        capability="cap",
        redis=redis,
        write=write,
        sourcing=sourcing,
    )
    thread = service.review_thread_id(user, datetime.now(UTC).date())
    cards = await conversations_repository.cards_for(db_session, user_id=user, thread_id=thread)
    texts = [c["event"]["block"]["text"] for c in cards if c["event"]["block"]["kind"] == "text"]
    assert any("Acme" in t and "Series A" in t and "news.example/acme" in t for t in texts)
    assert not any("stranger" in t.lower() for t in texts)

    again = await watcher.news(redis, sourcing, user_id=user, companies=api.saved)
    assert again == []  # already told


async def test_no_funding_data_means_no_news_and_no_failure(redis):
    class _Down(_Sourcing):
        async def funding_rounds(self, *, limit=100):
            raise RuntimeError("sourcing is down")

    found = await watcher.news(
        redis,
        _Down([]),
        user_id=uuid.uuid4(),
        companies=[{"domain": "acme.example", "name": "Acme", "goal_id": "g"}],
    )
    assert found == []
