"""A quick recommendation, answered inside the request: one short model call
for a sentence typed into a form. Nothing is stored."""

from __future__ import annotations

import logging
import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, model_validator

from app.agents.journey_recommender import agent as recommender
from app.core.deps import build_tools
from app.core.logging import exception_fields
from app.core.security.dependencies import caller_for
from app.core.security.service_auth import ServiceScope
from app.llm.registry import resolve
from app.llm.roles import AgentRole
from app.observability.recorder import JobSpec, observed_job

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1/journey-recommendation", tags=["journey-recommendation"])


class RecommendIn(BaseModel):
    user_id: uuid.UUID
    goal: str = Field(default="", max_length=600)
    about: str = Field(default="", max_length=600)
    # What onboarding found (role, company, skills), label to value.
    facts: dict[str, str] = Field(default_factory=dict, max_length=12)
    capability: str | None = Field(default=None, max_length=100)

    @model_validator(mode="after")
    def _something_to_read(self) -> RecommendIn:
        if not (self.goal.strip() or self.about.strip()):
            raise ValueError("goal or about is needed")
        return self


@router.post("", dependencies=[Depends(caller_for(ServiceScope.PLANS_READ))])
@observed_job(
    "journey_recommendation",
    lambda a: JobSpec(
        user_id=a["body"].user_id,
        thread_kind="recommend",
        # Never the capability: it is a credential.
        input=a["body"].model_dump(exclude={"capability"}),
    ),
)
async def recommend(body: RecommendIn) -> dict[str, Any]:
    tools = build_tools(body.capability)
    try:
        choice = await resolve(body.user_id, AgentRole.READER, tools.keys)
        facts = {k[:40]: v[:200] for k, v in body.facts.items()}
        return await recommender.recommend(choice, body.goal, about=body.about, facts=facts)
    except Exception as exc:  # noqa: BLE001 - the form falls back to its own reading
        logger.warning(
            "journey_recommendation.failed", extra={"extra_fields": exception_fields(exc)}
        )
        raise HTTPException(status_code=503, detail="Could not recommend a path") from exc
    finally:
        await tools.aclose()
