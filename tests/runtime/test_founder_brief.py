"""The founder brief: Market, Partnerships, Go to market and People for a
founder goal, from the latest customer search and our own data. Counts are
counted, not written; a problem must quote a proof the search read, word for
word, or it is dropped."""

from __future__ import annotations

import uuid
from typing import Any

from app.agents.market_mapper.agent import Insights, Problem
from app.founder_brief import service
from app.founder_brief.partners import partner

INPUT = {
    "product": {
        "name": "WAIVS",
        "works_with": ["Epic", "MendU", "Anthropic", "Linear"],
        "works_with_pages": [
            {"name": "Epic", "quote": "Works with Epic", "url": "https://waivs.test/apps"}
        ],
        "category": "Health",
    },
    "customer_types": [{"name": "Clinics", "buyer_titles": ["COO"]}],
    "customers": [
        {
            "name": "Acme Clinic",
            "domain": "acme.com",
            "customer_type": "Clinics",
            "why": "fits",
            "found_by": ["web_search", "hn_posts"],
            "proof": [{"quote": "We lose hours on post-op calls.", "url": "https://acme.com/blog"}],
            "buyer": {"name": "Ana", "title": "COO"},
        },
        {
            "name": "Beta Health",
            "domain": "beta.com",
            "customer_type": "Clinics",
            "why": "fits",
            "found_by": ["web_search"],
            "proof": [],
            "buyer": None,
        },
    ],
    "competitors": [{"name": "MendU", "website": "https://mendu.ai", "about": "Patient comms"}],
}


class _Api:
    def __init__(self, data: dict[str, Any]) -> None:
        self.data = data

    async def founder_brief_input(self, user_id, goal_id):
        return self.data


class _Sourcing:
    async def search_companies(self, *, q=None, country=None, hiring=False, limit=10):
        companies = [
            {"domain": "epic.com", "name": "Epic Inc."},
            {"domain": "epic-partner.com", "name": "Epic Partner"},
            {"domain": "mendu.ai", "name": "MendU"},
            {"domain": "misanthropic.org", "name": "Misanthropic"},
            {"domain": "philanthropic.org", "name": "Philanthropic"},
            {"domain": "linear.app", "name": "Linear"},
            {"domain": "linear.de", "name": "Linear GmbH"},
        ]
        return [c for c in companies if q.lower() in c["name"].lower()]

    async def funding_rounds(self, *, limit=100):
        return [
            {
                "domain": "mendu.ai",
                "company_name": "MendU",
                "stage": "Seed",
                "amount_usd": 2000000,
                "announced_on": "2026-11-01",
                "sources": [{"url": "https://news/x", "title": "t"}],
            },
            {
                "domain": "unrelated.com",
                "company_name": "Other",
                "stage": "A",
                "amount_usd": 1,
                "announced_on": "2026-11-01",
                "sources": [],
            },
        ]

    async def company_backers(self, domains):
        return [
            {
                "domain": "mendu.ai",
                "backers": [{"name": "Seed Fund", "portfolio_url": "https://sf/p"}],
            }
        ]


async def _write(data: dict[str, Any]) -> Insights:
    return Insights(
        problems=[
            Problem(
                problem="Post-op calls eat staff time",
                quote="We lose hours on post-op calls.",
                url="https://acme.com/blog",
            ),
            Problem(problem="Made up", quote="Nobody wrote this.", url="https://acme.com/blog"),
        ],
        read="Clinics want fewer calls.",
        topics=["post-op follow-up"],
        first_test="Write to five clinic COOs.",
    )


async def test_the_brief_counts_reads_our_data_and_keeps_only_quoted_problems():
    brief = await service.build(
        _Api(INPUT), _Sourcing(), _write, user_id=uuid.uuid4(), goal_id=uuid.uuid4()
    )

    assert brief["market"]["segments"] == [{"name": "Clinics", "count": 2}]
    assert [p["problem"] for p in brief["market"]["problems"]] == ["Post-op calls eat staff time"]
    assert [m["company"] for m in brief["market"]["movement"]] == ["MendU"]
    # Not a competitor, not a name that only contains the tool's, not one of two namesakes.
    assert brief["partners"] == [
        {
            "name": "Epic Inc.",
            "domain": "epic.com",
            "why": "Your site says your product works with Epic",
            "quote": "Works with Epic",
            "url": "https://waivs.test/apps",
        }
    ]
    assert brief["gtm"]["channels"][0] == {"name": "Web search", "count": 2}
    assert brief["people"]["buyers"] == [
        {"name": "Ana", "title": "COO", "company": "Acme Clinic", "domain": "acme.com"}
    ]
    assert brief["people"]["investors"] == [
        {"name": "Seed Fund", "portfolio_url": "https://sf/p", "backs": ["MendU"]}
    ]


async def test_without_a_customer_search_the_brief_says_so_and_asks_no_model():
    asked: list[Any] = []

    async def write(data):
        asked.append(data)

    brief = await service.build(
        _Api({**INPUT, "customers": []}),
        _Sourcing(),
        write,
        user_id=uuid.uuid4(),
        goal_id=uuid.uuid4(),
    )
    assert brief["searched"] is False and asked == []


async def test_a_brief_is_read_by_its_person_only_and_kept_as_the_goals_latest(redis):
    user, goal, job = uuid.uuid4(), uuid.uuid4(), uuid.uuid4().hex
    await service.queued(redis, job_id=job, user_id=user)
    await service.run(
        redis, _Api(INPUT), _Sourcing(), _write, job_id=job, user_id=user, goal_id=goal
    )

    assert (await service.read(redis, job_id=job, user_id=user))["status"] == "done"
    assert await service.read(redis, job_id=job, user_id=uuid.uuid4()) is None
    latest = await service.latest(redis, user_id=user, goal_id=goal)
    assert latest is not None and latest["result"]["market"]["segments"]
    assert await service.latest(redis, user_id=uuid.uuid4(), goal_id=goal) is None


async def test_a_saved_brief_drops_partners_matched_the_old_way(redis):
    user, goal = uuid.uuid4(), uuid.uuid4()
    old = {"name": "Philanthropic", "domain": "philanthropic.org", "why": "Works with Anthropic"}
    new = {**old, "name": "Epic", "url": None}
    await service._set(
        redis,
        service._latest_key(user, goal),
        user,
        60,
        status="done",
        result={"partners": [old, new]},
    )
    latest = await service.latest(redis, user_id=user, goal_id=goal)
    assert latest is not None and [p["name"] for p in latest["result"]["partners"]] == ["Epic"]


def test_a_tool_typed_in_by_hand_has_no_page():
    found = partner("Slack", {"name": "Slack", "domain": "slack.com"}, [])
    assert found["url"] is None and found["why"] == "You told us your product works with Slack"


async def test_the_brief_shows_each_step_as_it_happens(redis):
    from app.core.steps import StepLog

    seen: list[list[dict[str, Any]]] = []

    async def keep(steps: list[dict[str, Any]]) -> None:
        seen.append([dict(s) for s in steps])

    log = StepLog(keep)
    await service.build(
        _Api(INPUT), _Sourcing(), _write, user_id=uuid.uuid4(), goal_id=uuid.uuid4(), steps=log
    )

    final = seen[-1]
    assert [s["state"] for s in final] == ["done"] * len(final)
    labels = [s["label"] for s in final]
    assert labels[0] == "Reading your latest customer search"
    assert final[0]["detail"] == "2 customers, 1 competitor"
    assert any("partners" in label for label in labels)
    assert any(
        s["state"] == "running" for snapshot in seen for s in snapshot
    )  # shown while running

    user, job = uuid.uuid4(), uuid.uuid4().hex
    await service.queued(redis, job_id=job, user_id=user)
    await service.run(
        redis, _Api(INPUT), _Sourcing(), _write, job_id=job, user_id=user, goal_id=uuid.uuid4()
    )
    done = await service.read(redis, job_id=job, user_id=user)
    assert done["steps"] and done["steps"][-1]["state"] == "done"


async def test_a_step_that_breaks_shows_as_failed_and_the_brief_goes_on():
    from app.core.steps import StepLog

    class _Broken(_Sourcing):
        async def funding_rounds(self, *, limit=100):
            raise RuntimeError("down")

    seen: list[list[dict[str, Any]]] = []

    async def keep(steps):
        seen.append([dict(s) for s in steps])

    brief = await service.build(
        _Api(INPUT),
        _Broken(),
        _write,
        user_id=uuid.uuid4(),
        goal_id=uuid.uuid4(),
        steps=StepLog(keep),
    )
    funding = next(s for s in seen[-1] if "funding" in s["label"].lower())
    assert funding["state"] == "failed"
    assert brief["market"]["movement"] == []
