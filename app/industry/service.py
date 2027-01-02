"""Exploring an industry from the data we hold: companies grouped by their
industry, the roles they hire for, funding news and investors, counted; and
the Industry Mapper's short primer on top. Runs in the worker; the result
waits in Redis for a day, for the person who asked."""

from __future__ import annotations

import json
import logging
import uuid
from collections import Counter
from collections.abc import Awaitable, Callable
from datetime import date
from typing import Any

from redis.asyncio import Redis

from app.core.logging import exception_fields
from app.observability.context import mark_job_error

logger = logging.getLogger(__name__)

TTL_SECONDS = 24 * 3600
Writer = Callable[[dict[str, Any]], Awaitable[str]]


async def _quietly(fn: Callable[[], Awaitable[Any]], default: Any) -> Any:
    try:
        return await fn()
    except Exception as exc:  # noqa: BLE001 - a missing part leaves its section empty
        logger.warning("industry.part_failed", extra={"extra_fields": exception_fields(exc)})
        return default


async def build(sourcing: Any, write: Writer, *, industry: str) -> dict[str, Any]:
    found = await _quietly(lambda: sourcing.search_companies(q=industry, limit=30), [])
    jobs = await _quietly(lambda: sourcing.search_jobs(q=industry, limit=40), [])
    companies = sorted(found, key=lambda c: (-(c.get("open_jobs") or 0), c["name"]))
    domains = {c["domain"] for c in companies}
    names = {c["domain"]: c["name"] for c in companies}
    rounds = await _quietly(lambda: sourcing.funding_rounds(limit=100), [])
    backed = await _quietly(lambda: sourcing.company_backers(sorted(domains)[:20]), [])
    investors: dict[str, dict[str, Any]] = {}
    for item in backed:
        for backer in item.get("backers", []):
            entry = investors.setdefault(
                backer["name"],
                {"name": backer["name"], "portfolio_url": backer.get("portfolio_url"), "backs": []},
            )
            entry["backs"].append(names.get(item["domain"], item["domain"]))
    data: dict[str, Any] = {
        "industry": industry,
        "companies": [
            {
                "name": c["name"],
                "domain": c["domain"],
                "industry": c.get("industry"),
                "country": c.get("country"),
                "open_jobs": c.get("open_jobs") or 0,
            }
            for c in companies
        ],
        "sub_areas": [
            {"name": n, "count": k}
            for n, k in Counter(c.get("industry") or "Other" for c in companies).most_common()
        ],
        "roles": [
            {"title": t, "count": k} for t, k in Counter(j["title"] for j in jobs).most_common(10)
        ],
        "hiring": [
            {
                "title": j["title"],
                "company": names.get(j.get("domain", ""), j.get("domain")),
                "url": j.get("source_url"),
                "locations": j.get("locations", []),
            }
            for j in jobs[:20]
        ],
        "movement": [
            {
                "company": r.get("company_name") or r["domain"],
                "text": " ".join(filter(None, [r.get("stage"), "round"])),
                "amount_usd": r.get("amount_usd"),
                "date": r.get("announced_on"),
            }
            for r in rounds
            if r.get("domain") in domains
        ],
        "investors": list(investors.values()),
    }
    data["primer"] = await _quietly(lambda: write(data), "") if companies or jobs else ""
    return data


def job_id_for(user_id: uuid.UUID, industry: str, day: date) -> str:
    """One map per person, industry and day, whoever asks for it."""
    name = f"{user_id}:{' '.join(industry.split()).lower()}:{day.isoformat()}"
    return uuid.uuid5(uuid.NAMESPACE_URL, name).hex


def _key(job_id: str) -> str:
    return f"agents:industry:{job_id}"


async def _set(redis: Redis, job_id: str, user_id: uuid.UUID, **fields: Any) -> None:
    if fields.get("status") == "failed":
        # Shown as a failed run in the admin panel (app/observability), not only here.
        mark_job_error(str(fields.get("error") or "failed"))
    await redis.set(_key(job_id), json.dumps({"user_id": str(user_id), **fields}), ex=TTL_SECONDS)


async def queued(redis: Redis, *, job_id: str, user_id: uuid.UUID) -> None:
    await _set(redis, job_id, user_id, status="running")


async def read(redis: Redis, *, job_id: str, user_id: uuid.UUID) -> dict[str, Any] | None:
    raw = await redis.get(_key(job_id))
    if raw is None:
        return None
    data: dict[str, Any] = json.loads(raw)
    return data if data.pop("user_id") == str(user_id) else None


async def run(
    redis: Redis, sourcing: Any, write: Writer, *, job_id: str, user_id: uuid.UUID, industry: str
) -> None:
    try:
        result = await build(sourcing, write, industry=industry)
    except Exception as exc:  # noqa: BLE001
        logger.warning("industry.failed", extra={"extra_fields": exception_fields(exc)})
        await _set(redis, job_id, user_id, status="failed", error="explore_failed")
        return
    await _set(redis, job_id, user_id, status="done", result=result)
