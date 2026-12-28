from __future__ import annotations

import asyncio
import uuid
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response, status
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.conversations import approvals, repository, service
from app.conversations.locks import thread_lock
from app.conversations.schemas import History, MessageIn, ResumeIn, ThreadList, ThreadOut
from app.core.checkpointer import delete_threads
from app.core.database import get_db
from app.core.security.dependencies import caller_for
from app.core.security.service_auth import ServiceScope
from app.streaming.sse import sse_response, sse_stream

router = APIRouter(
    prefix="/v1/conversations",
    tags=["conversations"],
    dependencies=[Depends(caller_for(ServiceScope.CONVERSATIONS_WRITE))],
)
_THREAD = r"^[A-Za-z0-9_-]{8,64}$"
# Turns run as tasks that outlive the request; a reference keeps them alive.
_running: set[asyncio.Task[Any]] = set()


def _spawn(coro: Any) -> None:
    task = asyncio.create_task(coro)
    _running.add(task)
    task.add_done_callback(_running.discard)


@router.get("", response_model=ThreadList)
async def list_threads(
    user_id: uuid.UUID = Query(...), db: AsyncSession = Depends(get_db)
) -> ThreadList:
    rows = await repository.list_for_user(db, user_id=user_id)
    return ThreadList(
        items=[
            ThreadOut(thread_id=r.thread_id, title=r.title, updated_at=r.updated_at) for r in rows
        ]
    )


@router.get("/{thread_id}/messages", response_model=History)
async def open_thread(
    thread_id: str,
    request: Request,
    user_id: uuid.UUID = Query(...),
    db: AsyncSession = Depends(get_db),
) -> History:
    if not await repository.owned(db, user_id=user_id, thread_id=thread_id):
        raise HTTPException(status_code=404, detail="Thread not found")
    cards = await repository.cards_for(db, user_id=user_id, thread_id=thread_id)
    asked = [c["event"]["approval_id"] for c in cards if c["event"].get("approval_id")]
    live = await approvals.pending(request.app.state.redis, asked) if asked else set()
    items = await service.history(request.app.state.checkpointer, thread_id, cards, live)
    return History.model_validate({"items": items})


@router.delete("/{thread_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_thread(
    thread_id: str,
    request: Request,
    user_id: uuid.UUID = Query(...),
    db: AsyncSession = Depends(get_db),
) -> Response:
    async with thread_lock(request.app.state.redis, thread_id) as free:
        if not free:
            raise HTTPException(status_code=409, detail="A reply is still being written")
        if not await repository.delete_thread(db, user_id=user_id, thread_id=thread_id):
            raise HTTPException(status_code=404, detail="Thread not found")
        # History first: if that fails the row stays, so it can't outlive its owner.
        await delete_threads(request.app.state.checkpointer, [thread_id])
        await db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/{thread_id}/messages")
async def send_message(
    thread_id: str, body: MessageIn, request: Request, db: AsyncSession = Depends(get_db)
) -> StreamingResponse:
    if not _valid(thread_id):
        raise HTTPException(status_code=422, detail="Bad thread id")
    row, created = await repository.ensure(
        db, user_id=body.user_id, thread_id=thread_id, title=body.text
    )
    if row is None:
        raise HTTPException(status_code=404, detail="Thread not found")
    if created:
        # A new thread never inherits history left under a deleted thread's id;
        # cleared before the row commits, so a failure leaves no thread at all.
        await delete_threads(request.app.state.checkpointer, [thread_id])
    await db.commit()
    turn_id = uuid.uuid4().hex
    state = request.app.state
    _spawn(
        service.run_turn(
            state,
            user_id=body.user_id,
            thread_id=thread_id,
            turn_id=turn_id,
            text=body.text,
            capability=body.capability,
            goal_id=body.goal_id,
            viewing=body.viewing.model_dump(mode="json") if body.viewing else None,
            files=[f.model_dump(mode="json") for f in body.files],
        )
    )
    return sse_response(sse_stream(state.event_log, service.stream_key(thread_id, turn_id), None))


@router.get("/{thread_id}/turns/{turn_id}/events")
async def replay(
    thread_id: str,
    turn_id: str,
    request: Request,
    user_id: uuid.UUID = Query(...),
    last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
    db: AsyncSession = Depends(get_db),
) -> StreamingResponse:
    key = service.stream_key(thread_id, turn_id)
    log = request.app.state.event_log
    if not await repository.owned(db, user_id=user_id, thread_id=thread_id) or not (
        await log.exists(key)
    ):
        raise HTTPException(status_code=404, detail="Turn not found")
    return sse_response(sse_stream(log, key, last_event_id))


@router.post("/{thread_id}/resume")
async def resume(
    thread_id: str, body: ResumeIn, request: Request, db: AsyncSession = Depends(get_db)
) -> StreamingResponse:
    if not await repository.owned(db, user_id=body.user_id, thread_id=thread_id):
        raise HTTPException(status_code=404, detail="Thread not found")
    turn_id = uuid.uuid4().hex
    state = request.app.state
    _spawn(
        service.resume(
            state,
            user_id=body.user_id,
            thread_id=thread_id,
            turn_id=turn_id,
            approval_id=body.approval_id,
            approve=body.decision == "approve",
            capability=body.capability,
        )
    )
    return sse_response(sse_stream(state.event_log, service.stream_key(thread_id, turn_id), None))


def _valid(thread_id: str) -> bool:
    import re

    return re.fullmatch(_THREAD, thread_id) is not None
