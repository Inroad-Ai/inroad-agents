"""The only SQL for Ask Introlee threads."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.conversations.models import Conversation, ConversationFile


async def thread_ids_for_user(db: AsyncSession, user_id: uuid.UUID) -> list[str]:
    rows = await db.scalars(select(Conversation.thread_id).where(Conversation.user_id == user_id))
    return list(rows)


async def delete_for_user(db: AsyncSession, user_id: uuid.UUID) -> int:
    result = await db.execute(delete(Conversation).where(Conversation.user_id == user_id))
    return result.rowcount or 0  # type: ignore[attr-defined]


async def ensure(
    db: AsyncSession, *, user_id: uuid.UUID, thread_id: str, title: str
) -> tuple[Conversation | None, bool]:
    """(thread, created): created on first use. None if it belongs to someone else."""
    row = await db.scalar(select(Conversation).where(Conversation.thread_id == thread_id))
    if row is None:
        row = Conversation(user_id=user_id, thread_id=thread_id, title=title[:80])
        db.add(row)
        await db.flush()
        return row, True
    if row.user_id != user_id:
        return None, False
    await db.execute(
        update(Conversation)
        .where(Conversation.user_id == user_id, Conversation.id == row.id)
        .values(updated_at=func.now())
    )
    return row, False


async def owned(db: AsyncSession, *, user_id: uuid.UUID, thread_id: str) -> bool:
    return (
        await db.scalar(
            select(Conversation.id).where(
                Conversation.user_id == user_id, Conversation.thread_id == thread_id
            )
        )
    ) is not None


async def list_for_user(db: AsyncSession, *, user_id: uuid.UUID) -> list[Conversation]:
    rows = await db.scalars(
        select(Conversation)
        .where(Conversation.user_id == user_id)
        .order_by(Conversation.updated_at.desc())
        .limit(50)
    )
    return list(rows)


async def set_summary(
    db: AsyncSession, *, user_id: uuid.UUID, thread_id: str, summary: str
) -> None:
    await db.execute(
        update(Conversation)
        .where(Conversation.user_id == user_id, Conversation.thread_id == thread_id)
        .values(summary=summary)
    )


async def recent_summaries(
    db: AsyncSession, *, user_id: uuid.UUID, exclude_thread: str, limit: int = 5
) -> list[str]:
    """Summaries of the person's latest other threads, newest first."""
    rows = await db.scalars(
        select(Conversation.summary)
        .where(
            Conversation.user_id == user_id,
            Conversation.thread_id != exclude_thread,
            Conversation.summary.is_not(None),
        )
        .order_by(Conversation.updated_at.desc())
        .limit(limit)
    )
    return [s for s in rows if s]


async def delete_thread(db: AsyncSession, *, user_id: uuid.UUID, thread_id: str) -> bool:
    result = await db.execute(
        delete(Conversation).where(
            Conversation.user_id == user_id, Conversation.thread_id == thread_id
        )
    )
    return bool(result.rowcount)  # type: ignore[attr-defined]


async def delete_idle(db: AsyncSession, cutoff: datetime, limit: int = 500) -> list[str]:
    """Deletes threads of any user untouched since the cutoff, checked in the
    delete itself so a thread used meanwhile stays: for the clean-up job only."""
    idle = select(Conversation.id).where(Conversation.updated_at < cutoff).limit(limit)
    rows = await db.scalars(
        delete(Conversation)
        .where(Conversation.id.in_(idle), Conversation.updated_at < cutoff)
        .returning(Conversation.thread_id)
    )
    return list(rows)


async def cards_for(
    db: AsyncSession, *, user_id: uuid.UUID, thread_id: str
) -> list[dict[str, Any]]:
    cards = await db.scalar(
        select(Conversation.cards).where(
            Conversation.user_id == user_id, Conversation.thread_id == thread_id
        )
    )
    return list(cards or [])


async def add_cards(
    db: AsyncSession, *, user_id: uuid.UUID, thread_id: str, cards: list[dict[str, Any]]
) -> None:
    if not cards:
        return
    await db.execute(
        update(Conversation)
        .where(Conversation.user_id == user_id, Conversation.thread_id == thread_id)
        .values(cards=Conversation.cards + cards)
    )


async def decide_card(
    db: AsyncSession, *, user_id: uuid.UUID, thread_id: str, approval_id: str, decision: str
) -> int | None:
    """Records the outcome on the thread's approval card; returns its turn, or
    None when the thread holds no such card."""
    cards = await cards_for(db, user_id=user_id, thread_id=thread_id)
    turn = None
    for card in cards:
        if card["event"].get("approval_id") == approval_id:
            card["decided"] = decision
            turn = card["after"]
    if turn is not None:
        await db.execute(
            update(Conversation)
            .where(Conversation.user_id == user_id, Conversation.thread_id == thread_id)
            .values(cards=cards)
        )
    return turn


async def files_for(
    db: AsyncSession, *, user_id: uuid.UUID, thread_id: str
) -> list[dict[str, Any]]:
    """The thread's files in the order they came, without what they hold."""
    rows = await db.execute(
        select(
            ConversationFile.position,
            ConversationFile.upload_id,
            ConversationFile.name,
            ConversationFile.kind,
            ConversationFile.outline,
            ConversationFile.note,
        )
        .join(Conversation, Conversation.id == ConversationFile.conversation_id)
        .where(ConversationFile.user_id == user_id, Conversation.thread_id == thread_id)
        .order_by(ConversationFile.position)
    )
    return [
        {
            "ref": f"f{r.position}",
            "upload_id": str(r.upload_id),
            "name": r.name,
            "kind": r.kind,
            "outline": r.outline,
            "note": r.note,
        }
        for r in rows
    ]


async def keep_files(
    db: AsyncSession, *, user_id: uuid.UUID, thread_id: str, files: list[dict[str, Any]]
) -> None:
    """Adds files the thread does not hold yet. Call it under the thread's lock."""
    conversation_id = await db.scalar(
        select(Conversation.id).where(
            Conversation.user_id == user_id, Conversation.thread_id == thread_id
        )
    )
    if conversation_id is None:
        return
    held = await files_for(db, user_id=user_id, thread_id=thread_id)
    db.add_all(
        ConversationFile(
            user_id=user_id,
            conversation_id=conversation_id,
            upload_id=uuid.UUID(f["id"]),
            position=position,
            name=f["name"],
            kind=f["kind"],
            outline=f["outline"],
            note=f["note"],
            text=f["text"],
            sheets=f["sheets"],
        )
        for position, f in enumerate(files, start=len(held) + 1)
    )
    await db.flush()


async def open_file(
    db: AsyncSession, *, user_id: uuid.UUID, thread_id: str, ref: str
) -> dict[str, Any] | None:
    """What one of the thread's files holds, by the name the model uses for it."""
    if not ref[1:].isdecimal() or len(ref) > 4:
        return None
    row = (
        await db.execute(
            select(
                ConversationFile.name,
                ConversationFile.note,
                ConversationFile.text,
                ConversationFile.sheets,
            )
            .join(Conversation, Conversation.id == ConversationFile.conversation_id)
            .where(
                ConversationFile.user_id == user_id,
                Conversation.thread_id == thread_id,
                ConversationFile.position == int(ref[1:]),
            )
        )
    ).one_or_none()
    return dict(row._mapping) if row else None
