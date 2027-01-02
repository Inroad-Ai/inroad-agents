"""Pictures a person attached in Ask, read inside the request like an intake turn: one short
model call. Nothing is stored here."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends

from app.agents.image_reader import agent
from app.connectors.base import ConnectorUnavailable
from app.core.deps import Tools
from app.core.deps import build_tools as build_connectors
from app.core.errors import AppError
from app.core.logging import exception_fields
from app.core.security.dependencies import caller_for
from app.core.security.service_auth import ServiceScope
from app.files.schemas import ReadImagesIn, ReadImagesOut
from app.llm.errors import failure_fields, key_rejected, request_refused
from app.llm.registry import LLMNotConfigured, resolve
from app.llm.roles import AgentRole
from app.observability.recorder import JobSpec, observed_job

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1/files", tags=["files"])

_KEY_REJECTED = AppError(
    "llm_user_key_rejected", "The person's own key was rejected", status_code=409
)
_NOT_READ = AppError("images_not_read", "The pictures could not be read", status_code=502)


@router.post(
    "/read-images",
    response_model=ReadImagesOut,
    dependencies=[Depends(caller_for(ServiceScope.CONVERSATIONS_WRITE))],
)
@observed_job(
    "read_images",
    # Only how many: neither the pictures nor what they say is recorded.
    lambda a: JobSpec(
        user_id=a["body"].user_id,
        thread_kind="files",
        input={"pictures": len(a["body"].images)},
    ),
)
async def read_images(body: ReadImagesIn) -> ReadImagesOut:
    connectors = build_connectors(body.capability)
    try:
        try:
            choice = await resolve(body.user_id, AgentRole.READER, connectors.keys)
        except LLMNotConfigured as exc:
            raise AppError("llm_not_configured", "No model is set", status_code=503) from exc
        except ConnectorUnavailable as exc:
            raise (_KEY_REJECTED if exc.status == 409 else _NOT_READ) from exc
        try:
            return ReadImagesOut(text=await agent.read(choice, body.images))
        except Exception as exc:
            logger.warning("images.not_read", extra={"extra_fields": failure_fields(exc)})
            if choice.source == "user" and key_rejected(exc):
                await _mark_rejected(connectors, body)
                raise _KEY_REJECTED from exc
            if request_refused(exc):
                raise AppError(
                    "images_not_supported", "This model cannot read pictures", status_code=422
                ) from exc
            raise _NOT_READ from exc
    finally:
        await connectors.aclose()


async def _mark_rejected(connectors: Tools, body: ReadImagesIn) -> None:
    try:
        await connectors.api.key_rejected(body.user_id, AgentRole.READER.value)
    except Exception as exc:  # noqa: BLE001 - the person is told either way
        logger.warning("images.key_mark_failed", extra={"extra_fields": exception_fields(exc)})
