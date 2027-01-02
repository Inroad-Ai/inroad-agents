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
from app.journeys.playbooks import HANDED_OFF, default_plan
from app.llm.errors import failure_fields
from app.llm.factory import structured
from app.llm.registry import KeyResolver, resolve
from app.llm.roles import AgentRole
from app.observability.recorder import observed_step
from app.prompts.loader import load_prompt

logger = logging.getLogger(__name__)


@observed_step(
    "agent",
    "planner",
    output=lambda made: {
        "planner": made[1],
        "fell_back_to_playbook": made[1] == "playbook",
        "missions": [m.agent for m in made[0].missions],
    },
)
async def make_plan(
    user_id: uuid.UUID,
    goal: dict[str, Any],
    profile: dict[str, Any],
    resolver: KeyResolver,
    request: str | None = None,
    handed_off: bool = False,
) -> tuple[PlanSpec, str]:
    """(plan, planned_by): planned_by is the model id, or "playbook". `request`
    is what the person asked for this time (a project's sentence), if anything."""
    fallback = default_plan(goal, profile, handed_off=handed_off)
    if handed_off and goal.get("journey") in HANDED_OFF:
        # inroad-api's pipeline stages run in their fixed order; there is nothing to plan.
        return validate_plan(fallback, allow_handoff_only=True), "playbook"
    if goal.get("journey") == "explore" and request is None:
        # One map is the whole job; there is nothing to choose.
        return validate_plan(fallback, allow_handoff_only=True), "playbook"
    try:
        choice = await resolve(user_id, AgentRole.PLANNER, resolver)
        prompt = load_prompt(
            "super_agent_planner",
            catalog=describe(),
            goal=json.dumps({k: goal.get(k) for k in ("journey", "title", "intent")})[:3000],
            profile=json.dumps(profile)[:2000],
            default_plan=fallback.model_dump_json(),
            request=(request or "nothing beyond the goal")[:1000],
        )
        model = structured(choice, PlanSpec)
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
        logger.warning("planner.fallback", extra={"extra_fields": failure_fields(exc)})
        return validate_plan(fallback), "playbook"
