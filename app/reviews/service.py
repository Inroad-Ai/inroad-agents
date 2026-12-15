"""The daily review: for each active goal, most important first, look for
new matches when the last search is a week old and ask for the day's drafts.
The top goal gets more of the day's drafts. Sent messages that went quiet
get a written follow-up the person approves in that day's review thread;
nothing is sent without that approval. Every goal leaves an episode, so Ask
Inroad can tell the person what was done."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, date, datetime, timedelta
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.connectors.base import ConnectorUnavailable
from app.conversations import approvals
from app.conversations import repository as conversations_repository
from app.core.logging import exception_fields
from app.memory import repository as memory_repository
from app.reviews import watcher
from app.runs import repository as runs_repository
from app.runs import service as runs_service

logger = logging.getLogger(__name__)

REPLAN_AFTER = timedelta(days=7)
# Drafts per goal by priority rank; goals past the list get none today.
DRAFTS_BY_RANK = (3, 1, 1)
QUIET_DAYS = 7
FOLLOW_UPS_PER_DAY = 3
_REVIEW_THREADS = uuid.UUID("6f1c2a54-2b0e-4c55-9d7e-3f8a1b2c4d5e")

Writer = Callable[..., Awaitable[Any]]


def review_thread_id(user_id: uuid.UUID, day: date) -> str:
    """One Ask thread per person per day holds that day's follow-ups."""
    return str(uuid.uuid5(_REVIEW_THREADS, f"{user_id}:{day.isoformat()}"))


async def review(
    db: AsyncSession,
    arq: Any,
    api: Any,
    *,
    user_id: uuid.UUID,
    capability: str | None,
    redis: Any = None,
    write: Writer | None = None,
    sourcing: Any = None,
) -> list[str]:
    context = await api.context(user_id)
    goals = sorted(
        (g for g in context.get("goals", []) if g.get("status") == "active"),
        key=lambda g: (g.get("priority", 0), str(g["id"])),
    )
    now = datetime.now(UTC)
    notes = []
    cards: list[dict[str, Any]] = []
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
        proposed = 0
        if redis is not None and write is not None and goal.get("journey") == "founder":
            # inroad-api's drafting is written for job hunting; founders get the agents writer.
            firsts = await _first_messages(
                redis,
                api,
                write,
                user_id=user_id,
                goal=goal,
                profile=context.get("profile"),
                limit=drafts_wanted,
            )
            cards += firsts
            drafts = drafts + [
                {"domain": c["event"]["block"]["company"], "kind": "reach_out"}
                for c in firsts
                if c["event"]["type"] == "block"
            ]
        if redis is not None and write is not None:
            found = await _follow_ups(
                redis,
                api,
                write,
                user_id=user_id,
                goal=goal,
                profile=context.get("profile"),
                room=FOLLOW_UPS_PER_DAY
                - sum(c["event"]["type"] == "approval.required" for c in cards),
            )
            cards += found
            proposed = sum(c["event"]["type"] == "approval.required" for c in found)
        note = _note(str(goal.get("title") or "your goal"), drafts, searching, proposed)
        await memory_repository.add_episode(
            db,
            user_id=user_id,
            goal_id=goal_id,
            plan_id=None,
            summary=note,
            outcome={"trigger": "daily_review", "drafts": drafts, "searching": searching},
        )
        notes.append(note)
    if redis is not None and sourcing is not None:
        for line in await watcher.news(
            redis, sourcing, user_id=user_id, companies=context.get("saved_companies", [])
        ):
            cards.append(
                {"after": 0, "event": {"type": "block", "block": {"kind": "text", "text": line}}}
            )
    if cards:
        await _post_review(db, user_id=user_id, day=now.date(), cards=cards)
    await db.commit()
    return notes


async def _follow_ups(
    redis: Any,
    api: Any,
    write: Writer,
    *,
    user_id: uuid.UUID,
    goal: dict[str, Any],
    profile: Any,
    room: int,
) -> list[dict[str, Any]]:
    """For each quiet sent message: a follow-up written from the earlier
    message and the company's research, shown with a card that sends it only
    if the person approves."""
    if room <= 0:
        return []
    try:
        quiet = await api.quiet_threads(user_id, goal["id"], QUIET_DAYS)
    except ConnectorUnavailable as exc:
        logger.warning("review.quiet_failed", extra={"extra_fields": exception_fields(exc)})
        return []
    cards: list[dict[str, Any]] = []
    for thread in quiet[:room]:
        try:
            brief = await api.company_brief(user_id, goal["id"], thread["domain"])
            message = await write(
                sender={
                    "goal": {k: goal.get(k) for k in ("journey", "title", "intent")},
                    "profile": profile,
                },
                company={k: v for k, v in brief.items() if k != "people"},
                person={"name": thread["person_name"], "title": thread.get("person_title")},
                angle="",
                earlier={
                    "subject": thread["last_subject"],
                    "body": thread["last_body"],
                    "days_ago": thread["days_quiet"],
                },
            )
        except Exception as exc:  # noqa: BLE001 - one failed follow-up must not stop the review
            logger.warning("review.follow_up_failed", extra={"extra_fields": exception_fields(exc)})
            continue
        cards += await _proposal(
            redis,
            user_id=user_id,
            goal=goal,
            person_id=str(thread["person_id"]),
            person_name=thread["person_name"],
            company=thread.get("company_name") or thread["domain"],
            sequence=thread["next_sequence"],
            message=message,
            title=f"Send this follow-up to {thread['person_name']}?",
            detail=f"No reply in {thread['days_quiet']} days. It goes from your Gmail exactly"
            " as written. Not now skips it.",
        )
    return cards


async def _first_messages(
    redis: Any,
    api: Any,
    write: Writer,
    *,
    user_id: uuid.UUID,
    goal: dict[str, Any],
    profile: Any,
    limit: int,
) -> list[dict[str, Any]]:
    """A first message to each saved customer whose buyer has an email and no
    message yet, shown with a card that sends it only if the person approves."""
    try:
        fresh = await api.fresh_contacts(user_id, goal["id"], limit)
    except ConnectorUnavailable as exc:
        logger.warning("review.fresh_failed", extra={"extra_fields": exception_fields(exc)})
        return []
    cards: list[dict[str, Any]] = []
    for contact in fresh:
        try:
            brief = await api.company_brief(user_id, goal["id"], contact["domain"])
            message = await write(
                sender={
                    "goal": {k: goal.get(k) for k in ("journey", "title", "intent")},
                    "profile": profile,
                },
                company={k: v for k, v in brief.items() if k != "people"},
                person={"name": contact["person_name"], "title": contact.get("person_title")},
                angle="",
                earlier=None,
            )
        except Exception as exc:  # noqa: BLE001 - one failed message must not stop the review
            logger.warning("review.first_failed", extra={"extra_fields": exception_fields(exc)})
            continue
        cards += await _proposal(
            redis,
            user_id=user_id,
            goal=goal,
            person_id=str(contact["person_id"]),
            person_name=contact["person_name"],
            company=contact.get("company_name") or contact["domain"],
            sequence=0,
            message=message,
            title=f"Send this first message to {contact['person_name']}?",
            detail="It goes from your Gmail exactly as written. Not now keeps it in Review.",
        )
    return cards


async def _proposal(
    redis: Any,
    *,
    user_id: uuid.UUID,
    goal: dict[str, Any],
    person_id: str,
    person_name: str,
    company: str,
    sequence: int,
    message: Any,
    title: str,
    detail: str,
) -> list[dict[str, Any]]:
    """A written message and the card whose approval sends exactly that text."""
    payload = {
        "goal_id": str(goal["id"]),
        "person_id": person_id,
        "person_name": person_name,
        "sequence_index": sequence,
        "subject": message.subject,
        "body": message.body,
    }
    approval_id = await approvals.create(
        redis, user_id=user_id, kind="send_message", payload=payload
    )
    draft = {
        "kind": "draft",
        "subject": message.subject,
        "body": message.body,
        "personName": person_name,
        "company": company,
    }
    confirm = {
        "kind": "confirm",
        "approvalId": approval_id,
        "title": title,
        "detail": detail,
        "action": "send_message",
    }
    return [
        {"after": 0, "event": {"type": "block", "block": draft}},
        {
            "after": 0,
            "event": {"type": "approval.required", "approval_id": approval_id, "block": confirm},
        },
    ]


async def _post_review(
    db: AsyncSession, *, user_id: uuid.UUID, day: date, cards: list[dict[str, Any]]
) -> None:
    """The day's follow-ups as an Ask thread, so the person approves each one there."""
    thread_id = review_thread_id(user_id, day)
    row, _ = await conversations_repository.ensure(
        db, user_id=user_id, thread_id=thread_id, title=f"Daily review, {day:%d %b}"
    )
    if row is None:
        return
    asks = sum(c["event"]["type"] == "approval.required" for c in cards)
    news = sum(
        c["event"]["block"].get("kind") == "text" for c in cards if c["event"]["type"] == "block"
    )
    parts = []
    if asks:
        parts.append(
            f"I wrote {asks} message{'s' if asks != 1 else ''} for you: first messages to new"
            f" contacts, and follow-ups where {QUIET_DAYS} days passed with no reply. Each goes"
            " out only if you press Send it."
        )
    if news:
        parts.append(f"{news} piece{'s' if news != 1 else ''} of news about your companies:")
    intro = {
        "after": 0,
        "event": {"type": "block", "block": {"kind": "text", "text": " ".join(parts)}},
    }
    await conversations_repository.add_cards(
        db, user_id=user_id, thread_id=thread_id, cards=[intro, *cards]
    )


def _note(title: str, drafts: list[dict[str, Any]], searching: bool, follow_ups: int = 0) -> str:
    parts = []
    if follow_ups:
        parts.append(f"wrote {follow_ups} follow-up(s) to approve in today's review thread")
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
