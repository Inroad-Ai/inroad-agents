"""Exploring an industry from our own data: the companies in it grouped by
their industry, the roles they hire for, funding news and investors, and a
short primer the model writes from that list only, marked as a read."""

from __future__ import annotations

import uuid
from typing import Any

from app.industry import service


class _Sourcing:
    async def search_companies(self, *, q=None, country=None, hiring=False, limit=10):
        return [
            {
                "domain": "a.com",
                "name": "A Grid",
                "industry": "Energy storage",
                "country": "DE",
                "open_jobs": 3,
            },
            {
                "domain": "b.com",
                "name": "B Solar",
                "industry": "Solar",
                "country": "GB",
                "open_jobs": 0,
            },
            {
                "domain": "c.com",
                "name": "C Store",
                "industry": "Energy storage",
                "country": "DE",
                "open_jobs": 1,
            },
        ]

    async def search_jobs(self, *, q=None, country=None, remote=False, limit=20):
        return [
            {
                "domain": "a.com",
                "title": "Battery Engineer",
                "source_url": "https://a.com/1",
                "locations": ["Berlin"],
            },
            {
                "domain": "c.com",
                "title": "Battery Engineer",
                "source_url": "https://c.com/1",
                "locations": [],
            },
            {
                "domain": "a.com",
                "title": "Data Analyst",
                "source_url": "https://a.com/2",
                "locations": [],
            },
        ]

    async def funding_rounds(self, *, limit=100):
        return [
            {
                "domain": "a.com",
                "company_name": "A Grid",
                "stage": "Seed",
                "amount_usd": 1,
                "announced_on": "2026-11-01",
                "sources": [],
            }
        ]

    async def company_backers(self, domains):
        return [{"domain": "a.com", "backers": [{"name": "Green Fund", "portfolio_url": None}]}]


async def _write(data: dict[str, Any]) -> str:
    return "Storage firms in Germany are hiring battery engineers."


async def test_an_industry_is_counted_from_our_data_with_a_read_on_top():
    found = await service.build(_Sourcing(), _write, industry="energy storage")

    assert found["sub_areas"][0] == {"name": "Energy storage", "count": 2}
    assert found["roles"][0] == {"title": "Battery Engineer", "count": 2}
    assert [c["domain"] for c in found["companies"]] == [
        "a.com",
        "c.com",
        "b.com",
    ]  # most hiring first
    assert found["movement"][0]["company"] == "A Grid"
    assert found["investors"] == [
        {"name": "Green Fund", "portfolio_url": None, "backs": ["A Grid"]}
    ]
    assert found["primer"].startswith("Storage firms")


async def test_an_industry_with_nothing_in_our_data_asks_no_model():
    class _Empty(_Sourcing):
        async def search_companies(self, **kwargs):
            return []

        async def search_jobs(self, **kwargs):
            return []

    asked: list[Any] = []

    async def write(data):
        asked.append(data)
        return ""

    found = await service.build(_Empty(), write, industry="nothing here")
    assert found["companies"] == [] and found["primer"] == "" and asked == []


async def test_an_exploration_is_read_by_its_person_only(redis):
    user, job = uuid.uuid4(), uuid.uuid4().hex
    await service.queued(redis, job_id=job, user_id=user)
    await service.run(redis, _Sourcing(), _write, job_id=job, user_id=user, industry="storage")
    assert (await service.read(redis, job_id=job, user_id=user))["status"] == "done"
    assert await service.read(redis, job_id=job, user_id=uuid.uuid4()) is None
