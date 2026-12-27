"""The plan of a goal outside the four journeys. One model call says what this goal needs:
which companies, which people, what to research. Code builds the plan from it, over the
same catalogue as every journey, so the model never picks a stage, skips the research or
gets round a limit. When the model fails, the goal is still researched from its own words."""

from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field, field_validator

from app.catalog.plan import MissionSpec, PlanSpec, validate_plan
from app.core.settings import settings
from app.journeys.limits import LIMITS, Limit, Need
from app.journeys.playbooks import default_plan, own_words
from app.llm.errors import failure_fields
from app.llm.factory import structured
from app.llm.registry import KeyResolver, resolve
from app.llm.roles import AgentRole
from app.planner import sessions
from app.prompts.loader import load_prompt

logger = logging.getLogger(__name__)

GENERAL = "general"
MAX_SCOUTS = 2
# Higher than the judge's own default: here the only sign of fit is the words themselves.
MIN_SCORE = 50


def _line(value: object, limit: int) -> str:
    return " ".join(str(value or "").split())[:limit]


def _search_line(term: str) -> str:
    return f'Company search: "{term}"'


def _lines(value: object, count: int, limit: int) -> list[str]:
    found = [_line(v, limit) for v in value] if isinstance(value, list) else []
    return [v for v in found if len(v) > 1][:count]


class PeopleWanted(BaseModel):
    """Who a search should look for: inroad-api's MeetPeopleIntent, within its limits."""

    who: str = ""
    why: str = ""
    where: list[str] = Field(default_factory=list)

    @field_validator("who", mode="before")
    @classmethod
    def _who(cls, value: object) -> str:
        return _line(value, 200)

    @field_validator("why", mode="before")
    @classmethod
    def _why(cls, value: object) -> str:
        return _line(value, 500)

    @field_validator("where", mode="before")
    @classmethod
    def _where(cls, value: object) -> list[str]:
        return _lines(value, 5, 200)


class JourneyBrief(BaseModel):
    """What the model says a goal needs. A field out of shape is trimmed or left out: one
    long answer must not cost the person the whole plan."""

    need: Need
    good_result: str = ""
    companies: list[str] = Field(default_factory=list)
    country: str | None = None
    people: PeopleWanted | None = None
    research: list[str] = Field(default_factory=list)

    @field_validator("good_result", mode="before")
    @classmethod
    def _good_result(cls, value: object) -> str:
        return _line(value, 300)

    @field_validator("companies", mode="before")
    @classmethod
    def _companies(cls, value: object) -> list[str]:
        return _lines(value, MAX_SCOUTS, 100)

    @field_validator("country", mode="before")
    @classmethod
    def _country(cls, value: object) -> str | None:
        return value if isinstance(value, str) and re.fullmatch(r"[A-Z]{2}", value) else None


@dataclass(frozen=True)
class JourneyPlan:
    # None when the goal is one we refuse, or do not serve and cannot research.
    plan: PlanSpec | None
    planner: str
    # The goal as the missions read it, with what a good result is.
    goal: dict[str, Any]
    objectives: list[str]
    limit: Limit | None = None
    need: str = "find"

    @property
    def tried(self) -> list[str]:
        """What this run looks for, remembered so the next one looks elsewhere."""
        missions = self.plan.missions if self.plan else []
        terms = [str(m.brief["query"]) for m in missions if m.agent == "company_scout"]
        return [*self.objectives, *(_search_line(t) for t in terms)]


async def plan_journey(
    user_id: uuid.UUID,
    goal: dict[str, Any],
    profile: dict[str, Any],
    resolver: KeyResolver,
    *,
    tried: list[str],
    past: str,
    request: str | None = None,
) -> JourneyPlan:
    asked = [_line(request, 300)] if request else []
    try:
        choice = await resolve(user_id, AgentRole.PLANNER, resolver)
        prompt = load_prompt(
            "general_journey",
            limit=str(sessions.MAX_OBJECTIVES),
            goal=json.dumps({k: goal.get(k) for k in ("title", "intent")})[:3000],
            profile=json.dumps(profile)[:2000],
            tried="\n".join(f"- {t}" for t in tried) or "nothing yet",
            past=past[:2000] or "nothing yet",
            request=(request or "nothing beyond the goal")[:1000],
        )
        answer = await structured(choice, JourneyBrief).ainvoke(prompt.text)
        brief = JourneyBrief.model_validate(answer)
    except Exception as exc:  # noqa: BLE001 - every failure means the playbook runs
        logger.warning("journey.fallback", extra={"extra_fields": failure_fields(exc)})
        plan = default_plan(goal, profile)
        objectives = [m.brief["objective"] for m in plan.missions if m.agent == sessions.SESSION]
        return JourneyPlan(validate_plan(plan), "playbook", goal, objectives)
    planner = f"{choice.provider}:{choice.model}"
    logger.info(
        "journey.planned",
        extra={"extra_fields": {"prompt_version": prompt.version, "need": brief.need}},
    )
    limit = LIMITS.get(brief.need)
    if limit is not None and not limit.research:
        return JourneyPlan(None, planner, goal, [], limit, brief.need)
    return _built(brief, goal, profile, planner, limit, asked, tried)


def _built(
    brief: JourneyBrief,
    goal: dict[str, Any],
    profile: dict[str, Any],
    planner: str,
    limit: Limit | None,
    asked: list[str],
    tried: list[str],
) -> JourneyPlan:
    objectives: list[str] = []
    if settings.research_sessions_enabled:
        # Asked for again on purpose is not a repeat.
        objectives = [*asked, *sessions.clean(brief.research, [*tried, *asked])]
        objectives = objectives[: sessions.MAX_OBJECTIVES] or [own_words(goal)]
    searched = {t.casefold() for t in tried} if not asked else set()
    companies = [c for c in brief.companies if _search_line(c).casefold() not in searched]
    stages = [] if limit else _stages(brief, companies)
    if stages:
        plan = sessions.with_sessions(PlanSpec(missions=stages), objectives)
    elif objectives:
        plan = PlanSpec(missions=sessions.session_missions(objectives))
    elif limit:
        return JourneyPlan(None, planner, goal, [], limit, brief.need)
    else:
        plan = default_plan(goal, profile)
    plan = plan.model_copy(update={"rationale": brief.good_result})
    intent = {**(goal.get("intent") or {}), "good_result": brief.good_result}
    return JourneyPlan(
        validate_plan(plan, allow_handoff_only=True),
        planner,
        {**goal, "intent": intent},
        objectives,
        limit,
        brief.need,
    )


def _stages(brief: JourneyBrief, companies: list[str]) -> list[MissionSpec]:
    """Companies searched, judged and saved, then the people and a first message to the
    best of them: the stages the four journeys have, for what this goal needs."""
    missions: list[MissionSpec] = []

    def add(agent: str, fields: dict[str, Any], after: list[str] | None = None) -> str:
        mission_id = f"m{len(missions) + 1}"
        missions.append(MissionSpec(id=mission_id, agent=agent, brief=fields, after=after or []))
        return mission_id

    if companies:
        place = {"country": brief.country} if brief.country else {}
        scouts = [add("company_scout", {"query": term, **place}) for term in companies]
        judge = add("fit_judge", {"terms": companies, "min_score": MIN_SCORE}, scouts)
        add("match_saver", {"limit": 10}, [judge])
    if brief.people is not None and brief.people.who:
        people = add("people_search", brief.people.model_dump())
        add("outreach_handoff", {}, [people])
    return missions
