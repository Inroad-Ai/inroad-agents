"""The daily review: for each active goal, most important first, look for
new matches when the last search is a week old and ask for the day's drafts.
The top goal gets more of the day's drafts. Every goal leaves an episode, so
Ask Inroad can tell the person what was done. Nothing is ever sent."""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.connectors.base import ConnectorUnavailable
from app.core.logging import exception_fields
from app.memory import repository as memory_repository
from app.runs import repository as runs_repository
from app.runs import service as runs_service

logger = logging.getLogger(__name__)

REPLAN_AFTER = timedelta(days=7)
# Drafts per goal by priority rank; goals past the list get none today.
DRAFTS_BY_RANK = (3, 1, 1)


async def review(
    db: AsyncSession, arq: Any, api: Any, *, user_id: uuid.UUID, capability: str | None
) -> list[str]:
    context = await api.context(user_id)
    goals = sorted(
        (g for g in context.get("goals", []) if g.get("status") == "active"),
        key=lambda g: (g.get("priority", 0), str(g["id"])),
    )
    now = datetime.now(UTC)
    notes = []
    for goal, drafts_wanted in zip(goals, DRAFTS_BY_RANK, strict=False):
        goal_id = uuid.UUID(str(goal["id"]))
        last = await runs_repository.latest_plan_at(db, user_id=user_id, goal_id=goal_id)
        searching = last is None or now - last >= REPLAN_AFTER
        if searching:
            await runs_service.start(
                db,
                arq,
                user_id=user_id,
                goal_id=goal_id,
                run_id=None,
                trigger="daily_review",
                capability=capability,
            )
        try:
            drafts = await api.draft_today(user_id, goal_id, drafts_wanted)
        except ConnectorUnavailable as exc:
            logger.warning("review.drafts_failed", extra={"extra_fields": exception_fields(exc)})
            drafts = []
        note = _note(str(goal.get("title") or "your goal"), drafts, searching)
        await memory_repository.add_episode(
            db,
            user_id=user_id,
            goal_id=goal_id,
            plan_id=None,
            summary=note,
            outcome={"trigger": "daily_review", "drafts": drafts, "searching": searching},
        )
        notes.append(note)
    await db.commit()
    return notes


def _note(title: str, drafts: list[dict[str, Any]], searching: bool) -> str:
    parts = []
    if drafts:
        listed = ", ".join(
            f"{'a follow-up to' if d.get('kind') == 'follow_up' else 'a first message to'} "
            f"{d.get('domain')}"
            for d in drafts
        )
        parts.append(f"drafted {listed}, waiting in Review")
    if searching:
        parts.append("started a new search for matches")
    return f'Daily review of "{title}": ' + ("; ".join(parts) or "nothing new to draft") + "."
