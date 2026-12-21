"""The only SQL for memory facts and episodes."""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.memory.models import Episode, MemoryFact


async def delete_for_user(db: AsyncSession, user_id: uuid.UUID) -> int:
    deleted = 0
    for model in (MemoryFact, Episode):
        result = await db.execute(delete(model).where(model.user_id == user_id))
        deleted += result.rowcount or 0  # type: ignore[attr-defined]
    return deleted


async def propose(
    db: AsyncSession,
    *,
    user_id: uuid.UUID,
    section: str,
    key: str,
    value: Any,
    source_kind: str,
    source_ref: str | None,
    goal_id: uuid.UUID | None = None,
) -> MemoryFact:
    fact = MemoryFact(
        user_id=user_id,
        section=section,
        key=key,
        value=value,
        source_kind=source_kind,
        source_ref=source_ref,
        goal_id=goal_id,
        status="proposed",
    )
    db.add(fact)
    await db.flush()
    return fact


async def decide(
    db: AsyncSession, *, user_id: uuid.UUID, fact_id: uuid.UUID, confirm: bool
) -> MemoryFact | None:
    fact = await db.scalar(
        select(MemoryFact).where(
            MemoryFact.user_id == user_id,
            MemoryFact.id == fact_id,
            MemoryFact.status == "proposed",
        )
    )
    if fact is None:
        return None
    if confirm:
        # A newer fact on the same key replaces the old one, which stays as history.
        await db.execute(
            update(MemoryFact)
            .where(
                MemoryFact.user_id == user_id,
                MemoryFact.key == fact.key,
                MemoryFact.section == fact.section,
                MemoryFact.status == "confirmed",
            )
            .values(status="superseded", valid_to=func.now())
        )
        fact.status, fact.confirmed_at = "confirmed", func.now()
    else:
        fact.status = "rejected"
    await db.flush()
    return fact


async def confirmed(db: AsyncSession, *, user_id: uuid.UUID, limit: int = 50) -> list[MemoryFact]:
    rows = await db.scalars(
        select(MemoryFact)
        .where(MemoryFact.user_id == user_id, MemoryFact.status == "confirmed")
        .order_by(MemoryFact.confirmed_at.desc())
        .limit(limit)
    )
    return list(rows)


async def add_episode(
    db: AsyncSession,
    *,
    user_id: uuid.UUID,
    goal_id: uuid.UUID | None,
    plan_id: uuid.UUID | None,
    summary: str,
    outcome: dict[str, Any],
) -> None:
    db.add(
        Episode(user_id=user_id, goal_id=goal_id, plan_id=plan_id, summary=summary, outcome=outcome)
    )
    await db.flush()


async def recent_episodes(db: AsyncSession, *, user_id: uuid.UUID, limit: int = 5) -> list[Episode]:
    rows = await db.scalars(
        select(Episode)
        .where(Episode.user_id == user_id)
        .order_by(Episode.created_at.desc())
        .limit(limit)
    )
    return list(rows)


async def goal_episodes(
    db: AsyncSession, *, user_id: uuid.UUID, goal_id: uuid.UUID, limit: int = 5
) -> list[Episode]:
    rows = await db.scalars(
        select(Episode)
        .where(Episode.user_id == user_id, Episode.goal_id == goal_id)
        .order_by(Episode.created_at.desc())
        .limit(limit)
    )
    return list(rows)


async def latest_suggestions(
    db: AsyncSession, *, user_id: uuid.UUID, goal_id: uuid.UUID
) -> list[dict[str, Any]]:
    """The next steps the goal's newest run that wrote any suggested."""
    for episode in await goal_episodes(db, user_id=user_id, goal_id=goal_id):
        if episode.outcome.get("suggestions"):
            return list(episode.outcome["suggestions"])
    return []
