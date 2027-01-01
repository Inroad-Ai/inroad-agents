"""Research sessions around a journey's required missions. The model only proposes
objectives; code adds them as sessions beside the playbook, so the journey's own tested
search is never dropped or changed. Any model failure means no sessions, not a failed run."""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any

from pydantic import BaseModel, Field

from app.catalog.plan import MissionSpec, PlanSpec
from app.executor.budget import MAX_PARALLEL_SESSIONS
from app.llm.errors import failure_fields
from app.llm.factory import structured
from app.llm.registry import KeyResolver, resolve
from app.llm.roles import AgentRole
from app.observability.recorder import observed_step
from app.prompts.loader import load_prompt

logger = logging.getLogger(__name__)

SESSION = "research_session"
MAX_OBJECTIVES = 4


class ObjectiveList(BaseModel):
    objectives: list[str] = Field(default_factory=list, max_length=8)


class Suggestion(BaseModel):
    label: str = Field(min_length=3, max_length=60)
    reason: str = Field(min_length=3, max_length=240)
    objective: str = Field(min_length=8, max_length=300)


class SuggestionList(BaseModel):
    suggestions: list[Suggestion] = Field(default_factory=list, max_length=6)


def _next_ids(plan: PlanSpec, count: int) -> list[str]:
    used = {int(m.id[1:]) for m in plan.missions}
    top = max(used, default=0)
    return [f"m{top + i}" for i in range(1, count + 1)]


def _sessions_in(plan: PlanSpec) -> int:
    return sum(m.agent == SESSION for m in plan.missions)


def _new(plan: PlanSpec, objectives: list[str], room: int) -> list[MissionSpec]:
    chosen = objectives[: max(0, room)]
    return [
        MissionSpec(id=mission_id, agent=SESSION, brief={"objective": objective})
        for mission_id, objective in zip(_next_ids(plan, len(chosen)), chosen, strict=True)
    ]


def session_missions(objectives: list[str]) -> list[MissionSpec]:
    """A plan that is only research."""
    return [
        MissionSpec(id=f"m{i}", agent=SESSION, brief={"objective": objective})
        for i, objective in enumerate(objectives, start=1)
    ]


def with_sessions(plan: PlanSpec, objectives: list[str]) -> PlanSpec:
    """The plan with one session per objective, run beside its required missions and
    finished before the writers, who then also write to people the sessions found."""
    added = _new(plan, objectives, MAX_PARALLEL_SESSIONS - _sessions_in(plan))
    if not added:
        return plan
    writers = [m for m in plan.missions if m.agent == "outreach_handoff"]
    rest = [m for m in plan.missions if m.agent != "outreach_handoff"]
    ids = [m.id for m in added]
    updated = [m.model_copy(update={"after": [*m.after, *ids]}) for m in writers]
    return plan.model_copy(update={"missions": [*rest, *added, *updated]})


def round_plan(plan: PlanSpec, objectives: list[str]) -> PlanSpec | None:
    """Only the new sessions of a review round, with ids that continue the plan's; none
    without objectives. A round runs after the earlier ones, so it has its own room."""
    added = _new(plan, objectives, MAX_PARALLEL_SESSIONS)
    return PlanSpec(missions=added, rationale="A further round of research") if added else None


def clean(objectives: list[str], tried: list[str]) -> list[str]:
    seen = {" ".join(t.lower().split()) for t in tried}
    out: list[str] = []
    for raw in objectives:
        text = " ".join(raw.split())[:300]
        key = text.lower()
        if len(text) < 8 or key in seen:
            continue
        seen.add(key)
        out.append(text)
    return out[:MAX_OBJECTIVES]


@observed_step("agent", "pick_research_topics")
async def propose(
    user_id: uuid.UUID,
    goal: dict[str, Any],
    profile: dict[str, Any],
    resolver: KeyResolver,
    *,
    tried: list[str],
    past: str,
    request: str | None = None,
) -> list[str]:
    try:
        choice = await resolve(user_id, AgentRole.PLANNER, resolver)
        prompt = load_prompt(
            "session_planner",
            limit=str(MAX_OBJECTIVES),
            goal=json.dumps({k: goal.get(k) for k in ("journey", "title", "intent")})[:3000],
            profile=json.dumps(profile)[:2000],
            tried="\n".join(f"- {t}" for t in tried) or "nothing yet",
            past=past[:2000] or "nothing yet",
            request=(request or "nothing beyond the goal")[:1000],
        )
        answer = await structured(choice, ObjectiveList).ainvoke(prompt.text)
        return clean(ObjectiveList.model_validate(answer).objectives, tried)
    except Exception as exc:  # noqa: BLE001 - no model, no sessions; the playbook still runs
        logger.warning("sessions.propose_failed", extra={"extra_fields": failure_fields(exc)})
        return []


@observed_step("agent", "suggest_next_steps", output=lambda found: [s.model_dump() for s in found])
async def suggest(
    user_id: uuid.UUID,
    goal: dict[str, Any],
    resolver: KeyResolver,
    *,
    found: list[str],
    tried: list[str],
) -> list[Suggestion]:
    """Next steps for the goal, each an objective a person can press to run."""
    try:
        choice = await resolve(user_id, AgentRole.PLANNER, resolver)
        prompt = load_prompt(
            "next_steps",
            goal=json.dumps({k: goal.get(k) for k in ("journey", "title", "intent")})[:3000],
            found="\n".join(f"- {line}" for line in found[:30]) or "nothing",
            tried="\n".join(f"- {t}" for t in tried) or "nothing",
        )
        answer = await structured(choice, SuggestionList).ainvoke(prompt.text)
        tried_keys = {" ".join(t.lower().split()) for t in tried}
        return [
            s
            for s in SuggestionList.model_validate(answer).suggestions
            if " ".join(s.objective.lower().split()) not in tried_keys
        ][:4]
    except Exception as exc:  # noqa: BLE001 - suggestions are a bonus
        logger.warning("sessions.suggest_failed", extra={"extra_fields": failure_fields(exc)})
        return []
