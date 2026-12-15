"""A quick recommendation, answered inside the request: one short model call
for a sentence typed into a form. Nothing is stored."""

from __future__ import annotations

import logging
import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.agents.journey_recommender import agent as recommender
from app.core.deps import build_tools
from app.core.logging import exception_fields
from app.core.security.dependencies import caller_for
from app.core.security.service_auth import ServiceScope
from app.llm.registry import resolve
from app.llm.roles import AgentRole

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1/journey-recommendation", tags=["journey-recommendation"])


class RecommendIn(BaseModel):
    user_id: uuid.UUID
    goal: str = Field(min_length=1, max_length=600)
    capability: str | None = Field(default=None, max_length=100)


@router.post("", dependencies=[Depends(caller_for(ServiceScope.PLANS_READ))])
async def recommend(body: RecommendIn) -> dict[str, Any]:
    tools = build_tools(body.capability)
    try:
        choice = await resolve(body.user_id, AgentRole.READER, tools.keys)
        return await recommender.recommend(choice, body.goal)
    except Exception as exc:  # noqa: BLE001 - the form falls back to its own reading
        logger.warning(
            "journey_recommendation.failed", extra={"extra_fields": exception_fields(exc)}
        )
        raise HTTPException(status_code=503, detail="Could not recommend a path") from exc
    finally:
        await tools.aclose()
