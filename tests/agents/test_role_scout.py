"""Role Scout looks in the person's country first and widens once when
nothing is open there, so a place with no jobs does not end the search."""

from __future__ import annotations

import uuid
from typing import Any

from app.agents.role_scout.agent import Brief, run
from app.catalog.base import MissionContext


class _Sourcing:
    def __init__(self, by_country: dict[str | None, list[dict[str, Any]]]) -> None:
        self.by_country = by_country
        self.calls: list[str | None] = []

    async def search_jobs(self, **kwargs: Any) -> list[dict[str, Any]]:
        self.calls.append(kwargs["country"])
        return self.by_country.get(kwargs["country"], [])


def _job(domain: str) -> dict[str, Any]:
    return {
        "domain": domain,
        "title": "Backend Engineer",
        "source_url": f"https://{domain}/1",
        "locations": ["Remote - Worldwide"],
    }


def _ctx(sourcing: _Sourcing) -> MissionContext:
    return MissionContext(
        user_id=uuid.uuid4(),
        goal={},
        profile={},
        saved_domains=frozenset(),
        sourcing=sourcing,  # type: ignore[arg-type]
        api=None,  # type: ignore[arg-type]
    )


async def test_it_searches_everywhere_when_the_country_has_nothing():
    sourcing = _Sourcing({None: [_job("us.example")]})

    result = await run(_ctx(sourcing), Brief(roles=["Backend Engineer"], country="PK"), [])

    assert sourcing.calls == ["PK", None]
    assert [i["domain"] for i in result.items] == ["us.example"]


async def test_it_stays_in_the_country_when_there_are_jobs_there():
    sourcing = _Sourcing({"PK": [_job("pk.example")], None: [_job("us.example")]})

    result = await run(_ctx(sourcing), Brief(roles=["Backend Engineer"], country="PK"), [])

    assert sourcing.calls == ["PK"]
    assert [i["domain"] for i in result.items] == ["pk.example"]


async def test_it_keeps_the_posting_locations_so_remote_reach_can_be_judged():
    sourcing = _Sourcing({None: [_job("us.example")]})

    result = await run(_ctx(sourcing), Brief(roles=["Backend Engineer"]), [])

    assert result.items[0]["locations"] == ["Remote - Worldwide"]
