"""The planner: one structured model call that adjusts the default plan. Any
failure (no key, model error, invalid plan) falls back to the default plan,
so a model outage never stops a goal."""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any

from app.catalog.plan import InvalidPlan, PlanSpec, validate_plan
from app.catalog.registry import describe
from app.core.logging import exception_fields
from app.journeys.playbooks import default_plan
from app.llm.factory import build_chat_model
from app.llm.registry import KeyResolver, resolve
from app.llm.roles import AgentRole
from app.prompts.loader import load_prompt

logger = logging.getLogger(__name__)


async def make_plan(
    user_id: uuid.UUID,
    goal: dict[str, Any],
    profile: dict[str, Any],
    resolver: KeyResolver,
) -> tuple[PlanSpec, str]:
    """(plan, planned_by): planned_by is the model id, or "playbook"."""
    fallback = default_plan(goal, profile)
    try:
        choice = await resolve(user_id, AgentRole.PLANNER, resolver)
        prompt = load_prompt(
            "super_agent_planner",
            catalog=describe(),
            goal=json.dumps({k: goal.get(k) for k in ("journey", "title", "intent")})[:3000],
            profile=json.dumps(profile)[:2000],
            default_plan=fallback.model_dump_json(),
        )
        # Function calling, not strict JSON schema: briefs are free-form objects,
        # which strict mode refuses. The validator checks every brief instead.
        model = build_chat_model(choice).with_structured_output(PlanSpec, method="function_calling")
        planned = await model.ainvoke(prompt.text)
        plan = validate_plan(PlanSpec.model_validate(planned))
        logger.info(
            "planner.planned",
            extra={
                "extra_fields": {"prompt_version": prompt.version, "missions": len(plan.missions)}
            },
        )
        return plan, f"{choice.provider}:{choice.model}"
    except (InvalidPlan, Exception) as exc:  # noqa: BLE001 - every failure means the playbook runs
        logger.warning("planner.fallback", extra={"extra_fields": exception_fields(exc)})
        return validate_plan(fallback), "playbook"
