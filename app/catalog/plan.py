"""A plan: missions over the fixed catalogue. The validator is the one gate a
model-written plan passes before anything runs."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, ValidationError

from app.catalog.registry import CATALOG

MAX_MISSIONS = 8
SCOUTS = frozenset({"role_scout", "company_scout", "customer_scout"})


class MissionSpec(BaseModel):
    id: str = Field(pattern=r"^m[0-9]{1,2}$")
    agent: str
    brief: dict[str, Any] = Field(default_factory=dict)
    after: list[str] = Field(default_factory=list)


class PlanSpec(BaseModel):
    missions: list[MissionSpec] = Field(min_length=1, max_length=MAX_MISSIONS)
    rationale: str = Field(default="", max_length=500)


class InvalidPlan(ValueError):
    pass


def validate_plan(plan: PlanSpec) -> PlanSpec:
    """Unknown agents, bad briefs (limits above the agent's cap included),
    unknown or forward dependencies and cycles are all refused."""
    seen: set[str] = set()
    agents: dict[str, str] = {}
    for mission in plan.missions:
        agent = CATALOG.get(mission.agent)
        if agent is None:
            raise InvalidPlan(f"unknown agent {mission.agent!r}")
        if mission.id in seen:
            raise InvalidPlan(f"duplicate mission id {mission.id!r}")
        missing = [dep for dep in mission.after if dep not in seen]
        if missing:
            # Dependencies must point backwards, which also rules out cycles.
            raise InvalidPlan(f"{mission.id} depends on {missing} that do not come before it")
        try:
            agent.brief_model.model_validate(mission.brief)
        except ValidationError as exc:
            raise InvalidPlan(f"bad brief for {mission.id}") from exc
        if mission.agent == "fit_judge" and not any(agents[dep] in SCOUTS for dep in mission.after):
            # A judge with nothing upstream judges an empty list and silently keeps nothing.
            raise InvalidPlan(f"{mission.id} must judge at least one scout")
        if mission.agent == "match_saver":
            # Saving writes to the person's goal: only judged, critic-checked fits.
            kinds = {agents[dep] for dep in mission.after}
            if kinds != {"fit_judge"}:
                raise InvalidPlan(f"{mission.id} must save only after fit_judge")
        agents[mission.id] = mission.agent
        seen.add(mission.id)
    return plan
