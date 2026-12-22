"""A plan: missions over the fixed catalogue. The validator is the one gate a
model-written plan passes before anything runs."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field, ValidationError, field_validator

from app.catalog.registry import CATALOG, HANDOFF_ONLY
from app.executor.budget import MAX_PARALLEL_SESSIONS

MAX_MISSIONS = 8
SCOUTS = frozenset({"role_scout", "company_scout", "customer_scout"})


class MissionSpec(BaseModel):
    id: str = Field(pattern=r"^m[0-9]{1,2}$")
    agent: str
    brief: dict[str, Any] = Field(default_factory=dict)
    after: list[str] = Field(default_factory=list)

    @field_validator("brief", mode="before")
    @classmethod
    def _brief_from_json_text(cls, value: Any) -> Any:
        # Some providers return a nested object as JSON text in tool calls.
        if isinstance(value, str):
            try:
                return json.loads(value)
            except ValueError:
                return value
        return value


class PlanSpec(BaseModel):
    missions: list[MissionSpec] = Field(min_length=1, max_length=MAX_MISSIONS)
    rationale: str = Field(default="", max_length=500)


class InvalidPlan(ValueError):
    pass


def _words(brief: dict[str, Any]) -> set[str]:
    """The lowercase words a brief searches or judges by."""
    texts: list[str] = []
    for key in ("terms", "roles", "target_roles"):
        texts += [t for t in brief.get(key) or [] if isinstance(t, str)]
    if isinstance(brief.get("query"), str):
        texts.append(brief["query"])
    return {w for t in texts for w in t.lower().split() if len(w) > 2}


def validate_plan(plan: PlanSpec, *, allow_handoff_only: bool = False) -> PlanSpec:
    """Unknown agents, bad briefs (limits above the agent's cap included),
    unknown or forward dependencies and cycles are all refused, and so are
    the founder pipeline stages unless this is a handed-off founder run."""
    if sum(m.agent == "research_session" for m in plan.missions) > MAX_PARALLEL_SESSIONS:
        raise InvalidPlan("too many research sessions in one plan")
    seen: set[str] = set()
    agents: dict[str, str] = {}
    briefs: dict[str, dict[str, Any]] = {}
    for mission in plan.missions:
        agent = CATALOG.get(mission.agent)
        if agent is None:
            raise InvalidPlan(f"unknown agent {mission.agent!r}")
        if agent in HANDOFF_ONLY and not allow_handoff_only:
            raise InvalidPlan(f"{mission.agent!r} runs only in a handed-off founder run")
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
        if mission.agent == "fit_judge" and mission.brief.get("terms"):
            searched = set().union(*(_words(briefs[dep]) for dep in mission.after))
            if not _words({"terms": mission.brief["terms"]}) & searched:
                # The judge would test for words its scouts never searched: it keeps nothing.
                raise InvalidPlan(f"{mission.id} judges terms its scouts did not search")
        if mission.agent == "match_saver":
            # Saving writes to the person's goal: only judged, critic-checked fits.
            kinds = {agents[dep] for dep in mission.after}
            if kinds != {"fit_judge"}:
                raise InvalidPlan(f"{mission.id} must save only after fit_judge")
        agents[mission.id] = mission.agent
        briefs[mission.id] = mission.brief
        seen.add(mission.id)
    return plan
