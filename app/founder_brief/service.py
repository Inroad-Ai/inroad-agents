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
from app.core.steps import StepLog, counted
from app.founder_brief.partners import SEARCH_LIMIT, maker_of, partner
from app.observability.context import mark_job_error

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


async def build(
    api: Any,
    sourcing: Any,
    write: Writer,
    *,
    user_id: uuid.UUID,
    goal_id: uuid.UUID,
    steps: StepLog | None = None,
) -> dict[str, Any]:
    steps = steps or StepLog()
    async with steps.step("Reading your latest customer search") as step:
        data = await api.founder_brief_input(user_id, goal_id)
        customers, competitors = data.get("customers", []), data.get("competitors", [])
        step.detail = (
            f"{counted(len(customers), 'customer')}, {counted(len(competitors), 'competitor')}"
        )
    taken = {c["domain"] for c in customers if c.get("domain")} | {
        d for c in competitors if (d := _domain(c.get("website")))
    }
    names = {c["domain"]: c["name"] for c in customers if c.get("domain")}
    names |= {d: c["name"] for c in competitors if (d := _domain(c.get("website")))}

    partners: list[dict[str, Any]] = []
    product = data.get("product") or {}
    works_with = product.get("works_with", [])[:4]
    pages = product.get("works_with_pages", [])
    async with steps.step("Looking for partners in our company data", optional=True) as step:
        for term in works_with:
            company = maker_of(term, await sourcing.search_companies(q=term, limit=SEARCH_LIMIT))
            if company and company["domain"] not in taken | {p["domain"] for p in partners}:
                partners.append(partner(term, company, pages))
        step.detail = (
            counted(len(partners), "partner") + " found"
            if works_with
            else "Your product lists no tools it works with yet"
        )

    movement: list[dict[str, Any]] = []
    async with steps.step(
        "Checking funding news for your customers and competitors", optional=True
    ) as step:
        for r in await sourcing.funding_rounds(limit=100):
            if r.get("domain") in taken:
                movement.append(
                    {
                        "company": r.get("company_name") or r["domain"],
                        "text": " ".join(filter(None, [r.get("stage"), "round"])),
                        "amount_usd": r.get("amount_usd"),
                        "date": r.get("announced_on"),
                        "url": (r.get("sources") or [{}])[0].get("url"),
                    }
                )
        step.detail = counted(len(movement), "round") + " found" if movement else "No news yet"

    investors: dict[str, dict[str, Any]] = {}
    competitor_domains = [d for c in competitors if (d := _domain(c.get("website")))]
    async with steps.step("Looking up who backs your competitors", optional=True) as step:
        for item in await sourcing.company_backers(competitor_domains[:20]):
            for backer in item.get("backers", []):
                entry = investors.setdefault(
                    backer["name"],
                    {
                        "name": backer["name"],
                        "portfolio_url": backer.get("portfolio_url"),
                        "backs": [],
                    },
                )
                entry["backs"].append(names.get(item["domain"], item["domain"]))
        step.detail = (
            counted(len(investors), "investor") + " found" if investors else "None in our data yet"
        )

    insights = market_mapper.Insights()
    if customers:
        async with steps.step(
            "Reading what customers say on their own pages", optional=True
        ) as step:
            insights = market_mapper.ground(await write(data), data)
            step.detail = (
                counted(len(insights.problems), "problem") + ", each quoted from their pages"
            )

    channels = Counter(CHANNELS.get(s, s) for c in customers for s in c.get("found_by", []))
    async with steps.step("Putting your brief together") as step:
        brief = {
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
        step.detail = "Ready"
    return brief


def _key(job_id: str) -> str:
    return f"agents:founder-brief:{job_id}"


def _latest_key(user_id: uuid.UUID, goal_id: uuid.UUID) -> str:
    return f"agents:founder-brief:latest:{user_id}:{goal_id}"


async def _set(redis: Redis, key: str, user_id: uuid.UUID, ttl: int, **fields: Any) -> None:
    if fields.get("status") == "failed":
        # Shown as a failed run in the admin panel (app/observability), not only here.
        mark_job_error(str(fields.get("error") or "failed"))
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
    saved = await _get(redis, _latest_key(user_id, goal_id), user_id)
    if saved and saved.get("result"):
        # Briefs saved before partners named their proof matched parts of names.
        result = saved["result"]
        result["partners"] = [p for p in result.get("partners", []) if "url" in p]
    return saved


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
    async def show(steps: list[dict[str, Any]]) -> None:
        await _set(redis, _key(job_id), user_id, TTL_SECONDS, status="running", steps=steps)

    log = StepLog(show)
    try:
        brief = await build(api, sourcing, write, user_id=user_id, goal_id=goal_id, steps=log)
    except Exception as exc:  # noqa: BLE001 - the person sees a plain failure, not the cause
        logger.warning("founder_brief.failed", extra={"extra_fields": exception_fields(exc)})
        await _set(
            redis,
            _key(job_id),
            user_id,
            TTL_SECONDS,
            status="failed",
            error="brief_failed",
            steps=log.steps,
        )
        return
    await _set(
        redis, _key(job_id), user_id, TTL_SECONDS, status="done", result=brief, steps=log.steps
    )
    latest_key = _latest_key(user_id, goal_id)
    await _set(redis, latest_key, user_id, LATEST_TTL_SECONDS, status="done", result=brief)
