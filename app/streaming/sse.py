"""Serve one event stream as SSE, in the same shape as inroad-api's research
stream: `id: <seq>` + `data: <json>` per event, `: keep-alive` while idle,
done after a terminal event. A reconnect sends `Last-Event-ID` and gets only
what it missed. The work itself never runs here: this only tails the log."""

from __future__ import annotations

from collections.abc import AsyncIterator

from fastapi.responses import StreamingResponse

from app.streaming.events import TERMINAL, Event
from app.streaming.log import EventLog

KEEPALIVE = ": keep-alive\n\n"


def _frame(event: Event) -> str:
    return f"id: {event.seq}\ndata: {event.model_dump_json()}\n\n"


async def _start_after(log: EventLog, stream_key: str, last_event_id: str | None) -> int:
    """Malformed, or older than what is kept: replay from the start. Newer
    than the newest event: tail only."""
    try:
        wanted = int(last_event_id) if last_event_id is not None else 0
    except ValueError:
        return 0
    bounds = await log.bounds(stream_key)
    if bounds is None:
        return 0
    oldest, newest = bounds
    if wanted < oldest - 1:
        return 0
    return min(wanted, newest)


async def sse_stream(
    log: EventLog, stream_key: str, last_event_id: str | None, *, keepalive_s: float = 15.0
) -> AsyncIterator[str]:
    after = await _start_after(log, stream_key, last_event_id)
    pending = await log.read_after(stream_key, after)
    if not pending:
        # Reconnecting after the end: nothing more will come.
        latest = await log.latest(stream_key)
        if latest is not None and latest.type in TERMINAL and after >= (latest.seq or 0):
            return
    while True:
        if not pending:
            pending = await log.tail(stream_key, after, block_ms=max(1, int(keepalive_s * 1000)))
            if not pending:
                # A stream that existed and is gone (expired, or erased) will never resume.
                if after > 0 and not await log.exists(stream_key):
                    return
                yield KEEPALIVE
                continue
        for event in pending:
            yield _frame(event)
            after = event.seq or after
            if event.type in TERMINAL:
                return
        pending = []


def sse_response(stream: AsyncIterator[str]) -> StreamingResponse:
    return StreamingResponse(
        stream,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )
