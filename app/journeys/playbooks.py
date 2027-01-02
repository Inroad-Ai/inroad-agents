"""Default plans per journey. The planner starts from these and may adjust
them; if it fails, they run unchanged. A new journey is a new function here."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from app.agents.fit_judge.agent import country_of
from app.catalog.plan import MissionSpec, PlanSpec
from app.core.settings import settings


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


def _short(terms: list[str], n: int = 4) -> list[str]:
    out: list[str] = []
    for term in terms:
        term = " ".join(term.split())[:60]
        if len(term) >= 2 and term.lower() not in {t.lower() for t in out}:
            out.append(term)
    return out[:n]


def job_seeker(goal: dict[str, Any], profile: dict[str, Any]) -> PlanSpec:
    intent = goal.get("intent") or {}
    roles = _short(intent.get("target_roles") or profile.get("target_roles") or [goal["title"]])
    skills = _short(intent.get("skills") or profile.get("skills") or [], 1)
    prefs = {
        w.lower() for w in intent.get("work_preference") or profile.get("work_preference") or []
    }
    remote = "remote" in prefs
    role_brief: dict[str, Any] = {"roles": roles, "remote": remote}
    where = intent.get("location")
    home = country_of({"country": goal.get("country"), "location": where} if where else profile)
    if prefs and not remote and "relocation" not in prefs and home:
        # Onsite or hybrid only: roles elsewhere would never fit (fit_judge.place_check).
        role_brief["country"] = home
    missions = [
        MissionSpec(id="m1", agent="role_scout", brief=role_brief),
        MissionSpec(
            id="m2",
            agent="company_scout",
            brief={
                "query": skills[0] if skills else roles[0],
                "hiring": True,
                **({"country": role_brief["country"]} if "country" in role_brief else {}),
            },
        ),
        MissionSpec(
            id="m3",
            agent="fit_judge",
            brief={"target_roles": roles, "terms": skills},
            after=["m1", "m2"],
        ),
        MissionSpec(id="m4", agent="match_saver", brief={"limit": 10}, after=["m3"]),
    ]
    return PlanSpec(missions=missions, rationale="Job seeker default plan")


def _type_names(customer_types: Any) -> list[str]:
    """The name of each customer type (inroad-api's FounderIntent), else any text."""
    if isinstance(customer_types, list):
        names = [c["name"] for c in customer_types if isinstance(c, dict) and c.get("name")]
        if names:
            return names
    return _strings(customer_types)


def founder(goal: dict[str, Any], profile: dict[str, Any]) -> PlanSpec:
    intent = goal.get("intent") or {}
    product = intent.get("product") or {}
    category = (
        [product["category"]] if isinstance(product, dict) and product.get("category") else []
    )
    terms = _short(_type_names(intent.get("customer_types")) or category or [goal["title"]])
    scout_brief: dict[str, Any] = {"terms": terms}
    where = intent.get("where") or {}
    countries = where.get("countries") or [] if isinstance(where, dict) else []
    if where.get("scope") == "countries" and len(countries) == 1:
        # Search takes one country; several are left to the planner (one scout each).
        scout_brief["country"] = countries[0]
    return PlanSpec(
        missions=[
            MissionSpec(id="m1", agent="customer_scout", brief=scout_brief),
            MissionSpec(
                id="m2", agent="fit_judge", brief={"terms": terms, "min_score": 50}, after=["m1"]
            ),
            MissionSpec(id="m3", agent="match_saver", brief={"limit": 10}, after=["m2"]),
        ],
        rationale="Founder default plan",
    )


def founder_run(goal: dict[str, Any], profile: dict[str, Any]) -> PlanSpec:
    """A founder run handed off from inroad-api: its own pipeline, stage by stage."""
    stages = (
        "customer_search",
        "buyer_picker",
        "email_finder",
        "founder_saver",
        "outreach_handoff",
    )
    return PlanSpec(
        missions=[
            MissionSpec(id=f"m{i}", agent=agent, brief={}, after=[f"m{i - 1}"] if i > 1 else [])
            for i, agent in enumerate(stages, start=1)
        ],
        rationale="Founder customer search, handed off",
    )


def job_seeker_run(goal: dict[str, Any], profile: dict[str, Any]) -> PlanSpec:
    """A job search on inroad-api's own run: its search, then saving what fit."""
    return PlanSpec(
        missions=[
            MissionSpec(id="m1", agent="job_search", brief={}),
            MissionSpec(id="m2", agent="job_saver", brief={}, after=["m1"]),
        ],
        rationale="Job search, run by Introlee's own search",
    )


def meet_people_run(goal: dict[str, Any], profile: dict[str, Any]) -> PlanSpec:
    return PlanSpec(
        missions=[
            MissionSpec(id="m1", agent="people_search", brief={}),
            MissionSpec(id="m2", agent="outreach_handoff", brief={}, after=["m1"]),
        ],
        rationale="People to meet, found and written to",
    )


def explore(goal: dict[str, Any], profile: dict[str, Any]) -> PlanSpec:
    industry = (goal.get("intent") or {}).get("industry") or goal.get("title") or "industry"
    return PlanSpec(
        missions=[MissionSpec(id="m1", agent="industry_map", brief={"industry": industry[:80]})],
        rationale="A map of the industry",
    )


def own_words(goal: dict[str, Any]) -> str:
    """The goal as a research objective, when nothing better is known."""
    what = (goal.get("intent") or {}).get("what") or goal.get("title") or "this goal"
    return " ".join(f"Find what would move this goal forward: {what}".split())[:300]


HANDED_OFF: dict[str, Callable[[dict[str, Any], dict[str, Any]], PlanSpec]] = {
    "founder": founder_run,
    "job_seeker": job_seeker_run,
    "meet_people": meet_people_run,
}


def general(goal: dict[str, Any], profile: dict[str, Any]) -> PlanSpec:
    """A goal outside the four journeys when no model could read it (app/planner/journey.py
    plans it otherwise): research from the person's own words, which no search box takes."""
    if not settings.research_sessions_enabled:
        return shared(goal, profile)
    return PlanSpec(
        missions=[
            MissionSpec(id="m1", agent="research_session", brief={"objective": own_words(goal)})
        ],
        rationale="Research from the goal's own words",
    )


def shared(goal: dict[str, Any], profile: dict[str, Any]) -> PlanSpec:
    query = _short([goal.get("title") or ""] + _strings(goal.get("intent")), 1) or ["companies"]
    return PlanSpec(
        missions=[
            MissionSpec(id="m1", agent="company_scout", brief={"query": query[0]}),
            MissionSpec(id="m2", agent="fit_judge", brief={"terms": query}, after=["m1"]),
            MissionSpec(id="m3", agent="match_saver", brief={"limit": 10}, after=["m2"]),
        ],
        rationale="Shared capabilities for a goal without its own journey",
    )


PLAYBOOKS: dict[str, Callable[[dict[str, Any], dict[str, Any]], PlanSpec]] = {
    "job_seeker": job_seeker,
    "founder": founder,
    "explore": explore,
    "general": general,
}


def default_plan(
    goal: dict[str, Any], profile: dict[str, Any], *, handed_off: bool = False
) -> PlanSpec:
    if handed_off and goal.get("journey") in HANDED_OFF:
        return HANDED_OFF[goal["journey"]](goal, profile)
    return PLAYBOOKS.get(goal.get("journey", ""), shared)(goal, profile)
