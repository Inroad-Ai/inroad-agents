"""Pending approvals: an action the Concierge proposed (a new goal, a new
priority order, a fact to remember) waits here until the person approves or
rejects it. Taken once; another user's id never matches."""

from __future__ import annotations

import json
import uuid
from typing import Any

from redis.asyncio import Redis

TTL_SECONDS = 24 * 3600


def _key(approval_id: str) -> str:
    return f"agents:approval:{approval_id}"


async def create(redis: Redis, *, user_id: uuid.UUID, kind: str, payload: dict[str, Any]) -> str:
    approval_id = uuid.uuid4().hex
    body = json.dumps({"user_id": str(user_id), "kind": kind, "payload": payload})
    await redis.set(_key(approval_id), body, ex=TTL_SECONDS)
    return approval_id


async def take(redis: Redis, *, user_id: uuid.UUID, approval_id: str) -> dict[str, Any] | None:
    raw = await redis.get(_key(approval_id))
    if raw is None:
        return None
    data: dict[str, Any] = json.loads(raw)
    # Check the owner before taking it, so a stranger's guess can't destroy it.
    if data["user_id"] != str(user_id):
        return None
    # DEL returning 0 means a concurrent take won: the action runs once.
    if not await redis.delete(_key(approval_id)):
        return None
    return data


async def pending(redis: Redis, approval_ids: list[str]) -> set[str]:
    """Which of these approvals can still be answered."""
    return {a for a in approval_ids if await redis.exists(_key(a))}
