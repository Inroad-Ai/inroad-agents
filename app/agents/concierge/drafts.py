"""First messages written by inroad-api's own drafting, so the evidence, the checks
and the journey's writer are the ones the app uses. Nothing is sent from here."""

from __future__ import annotations

import asyncio
from typing import Any, Protocol

from app.agents.message_writer.agent import Message
from app.connectors.base import ConnectorUnavailable

OUTREACH_WAIT_SECONDS = 120
OUTREACH_POLL_SECONDS = 2.0
MAX_ANGLE_CHARS = 500

_NOT_USABLE = (
    "inroad-api could not write a message that sticks to what is known about this person, so "
    "none was written. Say so plainly and offer to research the company or look up people, "
    "then try again."
)


class DraftNotWritten(Exception):
    """The reason to tell the person, in words the chat can use."""


class _Api(Protocol):
    async def start_outreach_draft(self, *args: Any, **kwargs: Any) -> dict[str, Any]: ...

    async def outreach_draft_run(self, *args: Any, **kwargs: Any) -> dict[str, Any]: ...


async def written_by_api(
    api: _Api, user_id: Any, goal_id: str, person_id: str, angle: str
) -> Message:
    """Starts the draft, waits for the worker, and returns the email. Raises DraftNotWritten
    with the reason when there is no draft."""
    try:
        run = await api.start_outreach_draft(
            user_id, goal_id, person_id, angle=angle[:MAX_ANGLE_CHARS]
        )
        loop = asyncio.get_running_loop()
        deadline = loop.time() + OUTREACH_WAIT_SECONDS
        while True:
            result = await api.outreach_draft_run(user_id, goal_id, person_id, run["id"])
            if result["status"] == "completed":
                break
            if result["status"] == "failed":
                raise DraftNotWritten(_failure(result))
            if loop.time() >= deadline:
                raise DraftNotWritten("The draft is still being written. Ask again in a minute.")
            await asyncio.sleep(OUTREACH_POLL_SECONDS)
    except ConnectorUnavailable as exc:
        raise DraftNotWritten("The message could not be written right now.") from exc
    email = next((d for d in result.get("drafts", []) if d.get("channel") == "email"), None)
    if email is None:
        raise DraftNotWritten("No email was drafted for this person.")
    return Message(subject=email["subject"], body=email["body"])


def _failure(result: dict[str, Any]) -> str:
    if result.get("error_code") == "draft_not_usable":
        return _NOT_USABLE
    return str(result.get("error") or "The message could not be written.")
