"""The founder brief behind the Market, Partnerships, Go to market and People
views: counted from the latest customer search, read from our own data, and
the Market Mapper's grounded insights. It runs in the worker; the result
waits in Redis, the goal's latest for a week, for that person only."""

from __future__ import annotations

import json
import logging
import uuid
from collections import Counter
from collections.abc import Awaitable, Callable
from typing import Any

from redis.asyncio import Redis

from app.agents.market_mapper import agent as market_mapper
from app.core.logging import exception_fields

logger = logging.getLogger(__name__)

TTL_SECONDS = 24 * 3600
LATEST_TTL_SECONDS = 7 * 24 * 3600
Writer = Callable[[dict[str, Any]], Awaitable[Any]]

# Where the search found customers, as channels the founder can use too.
CHANNELS = {
    "web_search": "Web search",
    "company_discovery": "Company directories",
    "job_posts": "Job posts",
    "hn_posts": "Hacker News",
    "yc": "Y Combinator directory",
    "betalist": "BetaList",
    "github": "GitHub",
    "competitor_customers": "Competitors' customer lists",
    "overture": "Local business listings",
}


def _domain(url: str | None) -> str | None:
    if not url:
        return None
    host = url.split("//")[-1].split("/")[0].lower()
    return host.removeprefix("www.") or None


async def _quietly(fn: Callable[[], Awaitable[Any]], default: Any) -> Any:
    """A missing part of our data leaves its section empty, never fails the brief."""
    try:
        return await fn()
    except Exception as exc:  # noqa: BLE001
        logger.warning("founder_brief.part_failed", extra={"extra_fields": exception_fields(exc)})
        return default


async def build(
    api: Any, sourcing: Any, write: Writer, *, user_id: uuid.UUID, goal_id: uuid.UUID
) -> dict[str, Any]:
    data = await api.founder_brief_input(user_id, goal_id)
    customers, competitors = data.get("customers", []), data.get("competitors", [])
    taken = {c["domain"] for c in customers if c.get("domain")} | {
        d for c in competitors if (d := _domain(c.get("website")))
    }
    names = {c["domain"]: c["name"] for c in customers if c.get("domain")}
    names |= {d: c["name"] for c in competitors if (d := _domain(c.get("website")))}

    partners: list[dict[str, Any]] = []
    for term in (data.get("product") or {}).get("works_with", [])[:4]:

        async def search(t: str = term) -> list[dict[str, Any]]:
            found: list[dict[str, Any]] = await sourcing.search_companies(q=t, limit=5)
            return found

        found = await _quietly(search, [])
        for company in found:
            domain = company.get("domain")
            if domain and domain not in taken and domain not in {p["domain"] for p in partners}:
                partners.append(
                    {
                        "name": company.get("name") or domain,
                        "domain": domain,
                        "why": f"Works with {term}",
                    }
                )

    rounds = await _quietly(lambda: sourcing.funding_rounds(limit=100), [])
    movement = [
        {
            "company": r.get("company_name") or r["domain"],
            "text": " ".join(filter(None, [r.get("stage"), "round"])),
            "amount_usd": r.get("amount_usd"),
            "date": r.get("announced_on"),
            "url": (r.get("sources") or [{}])[0].get("url"),
        }
        for r in rounds
        if r.get("domain") in taken
    ]
    competitor_domains = [d for c in competitors if (d := _domain(c.get("website")))]
    backed = await _quietly(lambda: sourcing.company_backers(competitor_domains[:20]), [])
    investors: dict[str, dict[str, Any]] = {}
    for item in backed:
        for backer in item.get("backers", []):
            entry = investors.setdefault(
                backer["name"],
                {"name": backer["name"], "portfolio_url": backer.get("portfolio_url"), "backs": []},
            )
            entry["backs"].append(names.get(item["domain"], item["domain"]))

    channels = Counter(CHANNELS.get(s, s) for c in customers for s in c.get("found_by", []))
    insights = await write(data) if customers else None
    insights = market_mapper.ground(insights, data) if insights else market_mapper.Insights()
    return {
        "searched": bool(customers),
        "product": (data.get("product") or {}).get("name"),
        "market": {
            "segments": [
                {"name": n, "count": k}
                for n, k in Counter(c["customer_type"] for c in customers).most_common()
            ],
            "problems": [p.model_dump() for p in insights.problems],
            "movement": movement,
            "read": insights.read,
        },
        "partners": partners,
        "gtm": {
            "channels": [{"name": n, "count": k} for n, k in channels.most_common()],
            "topics": insights.topics,
            "first_test": insights.first_test,
        },
        "people": {
            "buyers": [
                {**c["buyer"], "company": c["name"], "domain": c.get("domain")}
                for c in customers
                if c.get("buyer")
            ],
            "investors": list(investors.values()),
        },
    }


def _key(job_id: str) -> str:
    return f"agents:founder-brief:{job_id}"


def _latest_key(user_id: uuid.UUID, goal_id: uuid.UUID) -> str:
    return f"agents:founder-brief:latest:{user_id}:{goal_id}"


async def _set(redis: Redis, key: str, user_id: uuid.UUID, ttl: int, **fields: Any) -> None:
    await redis.set(key, json.dumps({"user_id": str(user_id), **fields}), ex=ttl)


async def _get(redis: Redis, key: str, user_id: uuid.UUID) -> dict[str, Any] | None:
    raw = await redis.get(key)
    if raw is None:
        return None
    data: dict[str, Any] = json.loads(raw)
    return data if data.pop("user_id") == str(user_id) else None


async def queued(redis: Redis, *, job_id: str, user_id: uuid.UUID) -> None:
    await _set(redis, _key(job_id), user_id, TTL_SECONDS, status="running")


async def read(redis: Redis, *, job_id: str, user_id: uuid.UUID) -> dict[str, Any] | None:
    return await _get(redis, _key(job_id), user_id)


async def latest(redis: Redis, *, user_id: uuid.UUID, goal_id: uuid.UUID) -> dict[str, Any] | None:
    return await _get(redis, _latest_key(user_id, goal_id), user_id)


async def run(
    redis: Redis,
    api: Any,
    sourcing: Any,
    write: Writer,
    *,
    job_id: str,
    user_id: uuid.UUID,
    goal_id: uuid.UUID,
) -> None:
    try:
        brief = await build(api, sourcing, write, user_id=user_id, goal_id=goal_id)
    except Exception as exc:  # noqa: BLE001 - the person sees a plain failure, not the cause
        logger.warning("founder_brief.failed", extra={"extra_fields": exception_fields(exc)})
        await _set(redis, _key(job_id), user_id, TTL_SECONDS, status="failed", error="brief_failed")
        return
    await _set(redis, _key(job_id), user_id, TTL_SECONDS, status="done", result=brief)
    await _set(
        redis,
        _latest_key(user_id, goal_id),
        user_id,
        LATEST_TTL_SECONDS,
        status="done",
        result=brief,
    )
