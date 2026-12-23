"""One turn of onboarding intake, answered inside the request. The card is kept by
inroad-api; nothing is stored here."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.agents.intake import agent
from app.agents.intake.card import Card, Fact
from app.core.logging import exception_fields
from app.core.security.dependencies import caller_for
from app.core.security.service_auth import ServiceScope
from app.llm.intake_choice import intake_choice
from app.llm.registry import LLMNotConfigured

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1/intake", tags=["intake"])


class TurnIn(BaseModel):
    card: Card = Field(default_factory=Card)
    answer: str = Field(min_length=1, max_length=agent.MAX_ANSWER)
    question: str = Field(default="", max_length=300)
    facts: list[Fact] = Field(default_factory=list, max_length=12)


@router.post("/turn", dependencies=[Depends(caller_for(ServiceScope.PLANS_READ))])
async def intake_turn(body: TurnIn) -> dict[str, Any]:
    try:
        choice = intake_choice()
    except LLMNotConfigured as exc:
        raise HTTPException(status_code=503, detail="Intake is not configured") from exc
    try:
        return await agent.turn(
            choice, card=body.card, answer=body.answer, question=body.question, facts=body.facts
        )
    except Exception as exc:  # noqa: BLE001 - the web falls back to its fixed questions
        logger.warning("intake.failed", extra={"extra_fields": exception_fields(exc)})
        raise HTTPException(status_code=503, detail="Could not run intake") from exc
