"""A draft run inroad-api handed over: written by the Outreach Writer, then
finished with what happened. Only a failure of ours is "writer_failed", which
inroad-api answers by writing the draft itself."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from app.connectors.inroad_api.tools import DraftRefused, InroadApi
from app.core.logging import exception_fields
from app.observability.context import mark_job_error

logger = logging.getLogger(__name__)


async def draft(
    api: InroadApi,
    write: Callable[..., Awaitable[Any]],
    *,
    run_id: uuid.UUID,
    user_id: uuid.UUID,
    goal_id: str,
    person_id: str,
    sequence_index: int,
    angle: str,
    hold: bool,
) -> None:
    status, code = "completed", None
    try:
        await write(
            user_id,
            goal_id,
            person_id,
            sequence_index=sequence_index,
            angle=angle,
            hold=hold,
        )
    except DraftRefused as refused:
        status, code = "failed", refused.code
    except Exception as exc:  # noqa: BLE001 - inroad-api writes it instead
        logger.warning("outreach.writer_failed", extra={"extra_fields": exception_fields(exc)})
        status, code = "failed", "writer_failed"
    if code:
        mark_job_error(code)  # a failed run in the admin panel (app/observability)
    await api.finish_run(run_id, user_id, status, code)
