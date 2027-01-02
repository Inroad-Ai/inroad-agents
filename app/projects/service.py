"""Runs a project one step at a time: find, research, people, draft, then
stop at review for the person's approval. Each step reads what is already
done and only adds to it, so running a step twice is harmless and a project
survives a worker restart. Drafts go to Review; whether any are sent follows
the person's sending mode."""

from __future__ import annotations

import logging
import re
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.fit_judge.agent import country_of
from app.connectors.base import ConnectorUnavailable
from app.core.logging import exception_fields
from app.observability.recorder import JobSpec, observed_job
from app.projects import repository
from app.projects.models import Project
from app.runs import repository as runs_repository
from app.runs import service as runs_service
from app.streaming.log import EventLog

logger = logging.getLogger(__name__)

Outcome = Literal["next", "later", "stop"]

JOB = "run_project_job"
# What a project does, in order. Only the last step waits for the person.
STEPS = (
    ("find", "Find companies that fit what you asked for"),
    ("research", "Research each one"),
    ("people", "Find the right person at each"),
    ("draft", "Draft a first message to each person"),
    ("review", "You review the drafts"),
)
CAPABILITY_TTL_SECONDS = 3 * 60 * 60
RESEARCH_WAIT = timedelta(minutes=45)
RETRY_SECONDS = 60
# Research, contacts and drafts are a job seeker's; a founder's customers stop at review.
_FULL_JOURNEY = "job_seeker"
_LIKE = re.compile(r"\blike\s+([A-Z][\w.&-]*(?:\s+[A-Z][\w.&-]*){0,3})")


def _cap_key(project_id: uuid.UUID) -> str:
    return f"agents:project-capability:{project_id}"


def name_for(request: str) -> str:
    words = request.strip().rstrip(".?!").split()
    head = " ".join(words[:7])
    return (head[:1].upper() + head[1:] + ("..." if len(words) > 7 else ""))[:120] or "Project"


async def enqueue(arq: Any, project: Project, defer: int | None = None) -> None:
    await arq.enqueue_job(
        JOB,
        str(project.id),
        str(project.user_id),
        _job_id=f"project:{project.id}:{project.step}:{datetime.now(UTC):%Y%m%d%H%M}",
        _defer_by=defer,
    )


async def create(
    db: AsyncSession,
    arq: Any,
    redis: Any,
    *,
    user_id: uuid.UUID,
    goal: dict[str, Any],
    request: str,
    capability: str | None,
) -> Project:
    project = await repository.create(
        db,
        user_id=user_id,
        goal_id=uuid.UUID(str(goal["id"])),
        name=name_for(request),
        request=request,
        journey=str(goal.get("journey") or ""),
    )
    await db.commit()
    if capability:
        await redis.set(_cap_key(project.id), capability, ex=CAPABILITY_TTL_SECONDS)
    await enqueue(arq, project)
    return project


@observed_job(
    "project_step",
    lambda a: JobSpec(
        user_id=a["project"].user_id,
        thread_kind="project",
        thread_id=str(a["project"].id),
        input={"step": a["project"].step},
    ),
)
async def advance(
    db: AsyncSession, log: EventLog, redis: Any, api: Any, sourcing: Any, project: Project
) -> Outcome:
    """Runs the project's current step once."""
    if await repository.reload(db, project) is None or project.status != "running":
        return "stop"
    raw = await redis.get(_cap_key(project.id))
    if raw is None:
        project.status = "paused"
        project.note = "Paused. Resume it to carry on."
        await db.commit()
        return "stop"
    capability = raw.decode() if isinstance(raw, bytes) else str(raw)
    try:
        return await _STEP_RUNNERS[project.step](db, log, api, sourcing, project, capability)
    except ConnectorUnavailable as exc:
        logger.warning("project.step_failed", extra={"extra_fields": exception_fields(exc)})
        return "later"


def _goto(project: Project, step: str, note: str | None = None) -> Outcome:
    project.step = step
    project.step_started_at = datetime.now(UTC)
    project.updated_at = datetime.now(UTC)
    if note:
        project.note = note
    return "next"


async def _find(
    db: AsyncSession, log: EventLog, api: Any, sourcing: Any, project: Project, capability: str
) -> Outcome:
    request = project.request + await _lookalike_hint(sourcing, project.request)
    found = await _run_search(db, log, project, capability, request)
    carried = False
    if not found:
        found = await _nothing_new(db, api, project, capability)
        if not found:
            return "stop"
        carried = True
    project.companies = [
        {"domain": c["domain"], "name": c.get("name"), "fit_score": c.get("fit_score")}
        for c in found
    ]
    found_text = "1 company" if len(found) == 1 else f"{len(found)} companies"
    if project.journey != _FULL_JOURNEY:
        note = USING_SAVED if carried else f"{found_text} saved to your goal."
        _goto(project, "review", note)
        project.status = "waiting"
        await db.commit()
        return "stop"
    _goto(project, "research", USING_SAVED if carried else f"Found {found_text}. Researching them.")
    await db.commit()
    return "next"


USING_SAVED = "Using the matches you already have."
CARRY_ON_LIMIT = 3
# Why Fit Judge dropped things, in the words of "none fit ...".
_FIT_CAUSES = (
    ("excluded_place", "the places you left out"),
    ("place", "your place"),
    ("level", "your level"),
    ("title_words", "the roles you asked for"),
    ("below_floor", "your goal closely enough"),
)


def nothing_note(dropped: dict[str, int], *, has_location: bool) -> str:
    """What to tell the person when the search found nothing to save."""
    total = sum(dropped.values())
    if not total:
        return "Nothing in our data matched this. Try wider words or another country."
    causes = [label for key, label in _FIT_CAUSES if dropped.get(key)]
    if dropped.get("already_saved", 0) > sum(dropped.get(k, 0) for k, _ in _FIT_CAUSES):
        return "No new companies fit this: you already have what we found."
    if not causes:
        return f"{total} results were found but none could be used."
    note = f"{total} results were found but none fit {', '.join(causes[:-1])}"
    note += f" or {causes[-1]}." if len(causes) > 1 else f"{causes[0]}."
    if dropped.get("place") and not has_location:
        note += " Add your location in your profile."
    return note


async def _nothing_new(
    db: AsyncSession, api: Any, project: Project, capability: str
) -> list[dict[str, Any]]:
    """The search saved nothing. When it only turned up what the goal already
    has, carry on with the goal's saved matches; otherwise stop and say why."""
    payload: dict[str, Any] = {}
    if project.plan_id is not None:
        payload = await runs_repository.latest_payload(
            db, user_id=project.user_id, plan_id=project.plan_id, agent="fit_judge"
        )
    dropped = {k: int(v) for k, v in (payload.get("dropped") or {}).items()}
    context = await _api(api, capability).context(project.user_id)
    if dropped.get("already_saved"):
        mine = [
            c
            for c in context.get("saved_companies", [])
            if str(c.get("goal_id")) == str(project.goal_id)
        ]
        if mine:
            return mine[:CARRY_ON_LIMIT]
    project.status, project.error_code = "failed", "nothing_found"
    has_location = country_of(context.get("profile")) is not None
    project.note = nothing_note(dropped, has_location=has_location)
    logger.info(
        "project.stopped",
        extra={
            "extra_fields": {
                "project_id": str(project.id),
                "step": project.step,
                "error_code": project.error_code,
                "dropped": dropped,
            }
        },
    )
    await db.commit()
    return []


def _researched(company: dict[str, Any]) -> bool:
    return bool(company.get("researched")) or company.get("research") == "done"


async def _research(
    db: AsyncSession, log: EventLog, api: Any, sourcing: Any, project: Project, capability: str
) -> Outcome:
    domains = [c["domain"] for c in project.companies]
    tools = _api(api, capability)
    if not any(c.get("research_requested") for c in project.companies):
        # Every company the project saved, not only the few a save researches.
        await tools.request_research(project.user_id, project.goal_id, domains)
        project.companies = [{**c, "research_requested": True} for c in project.companies]
    rows = await tools.company_status(project.user_id, project.goal_id, domains)
    statuses = {s["domain"]: s for s in rows}
    project.companies = [{**c, **statuses.get(c["domain"], {})} for c in project.companies]
    queued = [c for c in project.companies if not _researched(c) and c.get("research") == "queued"]
    if queued and datetime.now(UTC) - project.step_started_at < RESEARCH_WAIT:
        await db.commit()
        return "later"
    done = sum(1 for c in project.companies if _researched(c))
    unread = len(domains) - done
    note = f"Researched {done} of {len(domains)} companies"
    note += f"; {unread} could not be read." if unread else "."
    _goto(project, "people", note)
    await db.commit()
    return "next"


async def _people(
    db: AsyncSession, log: EventLog, api: Any, sourcing: Any, project: Project, capability: str
) -> Outcome:
    targets = [
        c["domain"] for c in project.companies if _researched(c) and not c.get("has_contact")
    ]
    outcomes: dict[str, str] = {}
    if targets:
        rows = await _api(api, capability).find_people(project.user_id, project.goal_id, targets)
        outcomes = {r["domain"]: r["outcome"] for r in rows}
    project.companies = [
        {
            **c,
            "people": outcomes.get(c["domain"], c.get("people")),
            "has_contact": bool(c.get("has_contact")) or outcomes.get(c["domain"]) == "found",
        }
        for c in project.companies
    ]
    _goto(project, "draft", _people_note(project.companies, outcomes))
    await db.commit()
    return "next"


def _people_note(companies: list[dict[str, Any]], outcomes: dict[str, str]) -> str:
    total = len(companies)
    reached = sum(1 for c in companies if c.get("has_contact"))
    counts = {o: list(outcomes.values()).count(o) for o in set(outcomes.values())}
    parts = [f"Found someone to write to at {reached} of {total} companies."]
    if counts.get("found"):
        parts.append(f"Hunter found {counts['found']} where the company's site named no one.")
    if counts.get("no_key"):
        parts.append(
            f"{counts['no_key']} sites name no one: connect Hunter in Integrations "
            "to look people up there."
        )
    if counts.get("no_one"):
        parts.append(f"Hunter found no one at {counts['no_one']}.")
    if counts.get("cap_reached"):
        parts.append("Your contact lookups for this month are used up; they reset on the 1st.")
    return " ".join(parts)


async def _draft(
    db: AsyncSession, log: EventLog, api: Any, sourcing: Any, project: Project, capability: str
) -> Outcome:
    targets = [c["domain"] for c in project.companies if c.get("has_contact")]
    drafts = (
        await _api(api, capability).draft_today(
            project.user_id, project.goal_id, len(targets), domains=targets
        )
        if targets
        else []
    )
    drafted = {d["domain"] for d in drafts}
    project.companies = [{**c, "drafted": c["domain"] in drafted} for c in project.companies]
    count = len(drafted)
    found = project.note or ""  # what the people step found, kept for the person
    if count:
        note = (
            f"{count} draft{'' if count == 1 else 's'} in Review. With automatic sending on, "
            "strong verified ones are sent for you."
        )
    else:
        note = "No drafts: there was no one to write to."
    note = f"{note} {found}".strip()
    _goto(project, "review", note)
    project.status = "waiting"
    await db.commit()
    return "stop"


async def _review(
    db: AsyncSession, log: EventLog, api: Any, sourcing: Any, project: Project, capability: str
) -> Outcome:
    project.status = "waiting"
    await db.commit()
    return "stop"


_STEP_RUNNERS = {
    "find": _find,
    "research": _research,
    "people": _people,
    "draft": _draft,
    "review": _review,
}


def _api(api: Any, capability: str) -> Any:
    return api.with_capability(capability) if hasattr(api, "with_capability") else api


async def _run_search(
    db: AsyncSession, log: EventLog, project: Project, capability: str, request: str
) -> list[dict[str, Any]]:
    """The find step's plan, run here so the project owns it. Rerunning after a
    restart reads the plan's saved results instead of searching again."""
    if project.plan_id is None:
        plan = await runs_repository.create_plan(
            db,
            user_id=project.user_id,
            goal_id=project.goal_id,
            api_run_id=None,
            trigger="project",
            goal_intent_version=None,
        )
        project.plan_id = plan.id
        await db.commit()
        await runs_service.execute(
            db,
            log,
            plan_id=plan.id,
            user_id=project.user_id,
            capability=capability,
            request=request,
        )
    return await runs_repository.latest_items(
        db, user_id=project.user_id, plan_id=project.plan_id, agent="match_saver"
    )


async def _lookalike_hint(sourcing: Any, request: str) -> str:
    """ "companies like Ledgerline": what we hold on Ledgerline, so the planner
    can search for its kind of company."""
    match = _LIKE.search(request)
    if not match:
        return ""
    try:
        found = await sourcing.search_companies(q=match.group(1), limit=1)
    except ConnectorUnavailable:
        return ""
    if not found:
        return ""
    c = found[0]
    return (
        f" ({match.group(1)} in our data: {c.get('name')}, {c.get('domain')}, "
        f"industry {c.get('industry') or 'unknown'}, country {c.get('country') or 'unknown'})"
    )


async def pause(db: AsyncSession, *, user_id: uuid.UUID, project_id: uuid.UUID) -> Project | None:
    project = await repository.get(db, user_id=user_id, project_id=project_id)
    if project is None or project.status != "running":
        return project
    project.status, project.note = "paused", "Paused."
    await db.commit()
    return project


async def resume(
    db: AsyncSession,
    arq: Any,
    redis: Any,
    *,
    user_id: uuid.UUID,
    project_id: uuid.UUID,
    capability: str | None,
) -> Project | None:
    project = await repository.get(db, user_id=user_id, project_id=project_id)
    if project is None or project.status != "paused":
        return project
    project.status, project.note = "running", "Carrying on."
    await db.commit()
    if capability:
        await redis.set(_cap_key(project.id), capability, ex=CAPABILITY_TTL_SECONDS)
    await enqueue(arq, project)
    return project


async def approve(db: AsyncSession, *, user_id: uuid.UUID, project_id: uuid.UUID) -> Project | None:
    """The person reviewed the drafts. Marks the project done; sends nothing."""
    project = await repository.get(db, user_id=user_id, project_id=project_id)
    if project is None or project.status != "waiting":
        return None
    project.status, project.approved_at = "done", datetime.now(UTC)
    await db.commit()
    return project


async def forget_capabilities(redis: Any, project_ids: list[uuid.UUID]) -> None:
    if project_ids:
        await redis.delete(*(_cap_key(p) for p in project_ids))
