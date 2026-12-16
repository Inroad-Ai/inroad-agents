"""A reopened Ask thread shows the cards it showed live: the draft, and the
approval with its outcome (approved, rejected, still open, or expired)."""

from __future__ import annotations

import uuid

from langchain_core.messages import AIMessage, HumanMessage

from app.conversations import approvals, service
from app.conversations import repository as conversations_repository
from app.conversations.models import Conversation
from app.streaming.emitter import Emitter
from app.streaming.events import ApprovalRequired, BlockEvent

DRAFT = {"kind": "draft", "subject": "Hi", "body": "Hello Ahmed", "personName": "Ahmed"}
CARD = {"title": "Keep this message", "detail": "It waits in Review", "action": "save_draft"}


async def test_a_turns_cards_are_kept_without_its_text_blocks(db_session, log):
    user = uuid.uuid4()
    db_session.add(Conversation(user_id=user, thread_id="t-cards", title="x"))
    await db_session.flush()
    emitter = Emitter(log, "turn:t-cards:u1")
    await emitter.emit(BlockEvent(block={"kind": "text", "text": "Kept in Review."}))
    await emitter.emit(BlockEvent(block=DRAFT))
    await emitter.emit(ApprovalRequired(approval_id="a1", block=CARD))

    await service.keep_cards(
        db_session, log, user_id=user, thread_id="t-cards", key="turn:t-cards:u1", after=1
    )

    cards = await conversations_repository.cards_for(db_session, user_id=user, thread_id="t-cards")
    assert [c["event"]["type"] for c in cards] == ["block", "approval.required"]
    assert cards[0]["after"] == 1 and cards[1]["event"]["approval_id"] == "a1"
    # Another user's id never writes to the thread.
    await service.keep_cards(
        db_session, log, user_id=uuid.uuid4(), thread_id="t-cards", key="turn:t-cards:u1", after=2
    )
    assert (
        len(await conversations_repository.cards_for(db_session, user_id=user, thread_id="t-cards"))
        == 2
    )


async def test_history_puts_each_card_on_its_turns_answer_with_its_outcome(db_session, redis):
    user = uuid.uuid4()
    db_session.add(Conversation(user_id=user, thread_id="t-hist", title="x"))
    await db_session.flush()
    open_id = await approvals.create(redis, user_id=user, kind="save_draft", payload={})
    await conversations_repository.add_cards(
        db_session,
        user_id=user,
        thread_id="t-hist",
        cards=[
            {"after": 1, "event": {"type": "block", "block": DRAFT}},
            {
                "after": 1,
                "event": {"type": "approval.required", "approval_id": "done", "block": CARD},
            },
            {
                "after": 2,
                "event": {"type": "approval.required", "approval_id": "gone", "block": CARD},
            },
            {
                "after": 2,
                "event": {"type": "approval.required", "approval_id": open_id, "block": CARD},
            },
        ],
    )
    assert (
        await conversations_repository.decide_card(
            db_session, user_id=user, thread_id="t-hist", approval_id="done", decision="approve"
        )
        == 1
    )
    messages = [
        HumanMessage("Reach out at MOZN"),
        AIMessage("Here is a draft."),
        HumanMessage("And one more"),
    ]
    cards = await conversations_repository.cards_for(db_session, user_id=user, thread_id="t-hist")
    live = await approvals.pending(redis, [open_id, "gone"])

    items = service.history_items(messages, cards, live)

    assert [i["role"] for i in items] == ["user", "assistant", "user", "assistant"]
    first, second = items[1]["cards"], items[3]["cards"]
    assert first[0]["block"] == DRAFT and first[1]["decided"] == "approve"
    assert second[0]["decided"] == "expired" and "decided" not in second[1]
    assert items[3]["text"] == ""
