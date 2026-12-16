"""The Watcher: news about the companies a person is working on, read from our
own data (funding rounds sourcing holds), told once in the day's review thread.
It reads, never acts: nothing is drafted or sent because of news."""

from __future__ import annotations

import logging
import uuid
from typing import Any

from redis.asyncio import Redis

from app.core.logging import exception_fields

logger = logging.getLogger(__name__)

SEEN_TTL_SECONDS = 90 * 24 * 3600
MAX_NEWS = 5
_DONE_STAGES = ("closed", "rejected")


def _seen_key(user_id: uuid.UUID) -> str:
    return f"agents:watch:seen:{user_id}"


def _line(company: str, r: dict[str, Any]) -> str:
    amount = f", ${r['amount_usd']:,}" if r.get("amount_usd") else ""
    source = (r.get("sources") or [{}])[0].get("url")
    text = (
        f"{company} announced a {r.get('stage') or 'funding'} round{amount} ({r['announced_on']})."
    )
    return f"{text} Source: {source}" if source else text


async def news(
    redis: Redis, sourcing: Any, *, user_id: uuid.UUID, companies: list[dict[str, Any]]
) -> list[str]:
    """New funding rounds for the person's open companies, as one line each,
    never one told before."""
    tracked = {
        c["domain"]: c.get("name") or c["domain"]
        for c in companies
        if c.get("stage") not in _DONE_STAGES
    }
    if not tracked:
        return []
    try:
        rounds = await sourcing.funding_rounds(limit=100)
    except Exception as exc:  # noqa: BLE001 - no news data is no news, not a failed review
        logger.warning("watcher.rounds_failed", extra={"extra_fields": exception_fields(exc)})
        return []
    lines: list[str] = []
    for r in rounds:
        if r.get("domain") not in tracked or len(lines) >= MAX_NEWS:
            continue
        told: int = await redis.sadd(_seen_key(user_id), str(r["round_id"]))  # type: ignore[misc]
        if told:
            lines.append(_line(tracked[r["domain"]], r))
    if lines:
        await redis.expire(_seen_key(user_id), SEEN_TTL_SECONDS)
    return lines
