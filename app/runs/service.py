"""Starting and running a goal plan. Starting is fast (a row and a queued
job); the run itself happens in the worker."""

from __future__ import annotations

import logging
import uuid
from typing import Any

from arq.connections import ArqRedis
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.session.agent import AGENT as RESEARCH_SESSION
from app.catalog.base import MissionContext, MissionResult
from app.catalog.plan import PlanSpec, validate_plan
from app.catalog.registry import CATALOG
from app.connectors.base import ConnectorUnavailable
from app.connectors.inroad_api.tools import InroadApi
from app.context import builder
from app.core.deps import build_tools
from app.core.logging import exception_fields
from app.core.security.capability import Capability
from app.core.settings import settings
from app.executor.budget import MAX_ROUNDS, RunBudget
from app.executor.runner import run_plan
from app.journeys.limits import LIMITS, Limit
from app.memory import repository as memory_repository
from app.observability.context import annotate_job, chat_thread
from app.observability.recorder import JobSpec, observed_job, observed_step
from app.planner import sessions
from app.planner.journey import GENERAL, plan_journey
from app.planner.planner import make_plan
from app.runs import repository
from app.runs.general import general_line
from app.streaming.emitter import Emitter
from app.streaming.events import PlanFinished, PlanReady
from app.streaming.log import EventLog

logger = logging.getLogger(__name__)


def stream_key(plan_id: uuid.UUID) -> str:
    return f"plan:{plan_id}"


async def start(
    db: AsyncSession,
    arq: ArqRedis,
    *,
    user_id: uuid.UUID,
    goal_id: uuid.UUID,
    run_id: uuid.UUID | None,
    trigger: str,
    capability: str | None,
    request: str | None = None,
) -> uuid.UUID:
    if trigger == "goal_changed":
        await repository.cancel_goal_plans(db, user_id=user_id, goal_id=goal_id)
    plan = await repository.create_plan(
        db,
        user_id=user_id,
        goal_id=goal_id,
        api_run_id=run_id,
        trigger=trigger,
        goal_intent_version=None,
    )
    await db.commit()
    # Passed only when set: a worker still on the older code does not know it.
    chat = chat_thread()
    parent: dict[str, Any] = {"parent_thread_id": chat} if chat else {}
    await arq.enqueue_job(
        "run_plan_job",
        str(plan.id),
        str(user_id),
        Capability.wrap(capability),
        request,
        **parent,
        _job_id=f"plan:{plan.id}",
    )
    return plan.id


def steps_from(events: list[Any]) -> list[dict[str, Any]]:
    """The planning, then each mission once in the order it started: what it
    found once it ended. Planning is most of a short run, so it shows first."""
    planning = {"label": "Planning your search", "state": "running", "detail": None}
    steps: dict[str, dict[str, Any]] = {"plan": planning}
    for event in events:
        if event.type == "plan.ready":
            planning.update(state="done", detail=f"{len(event.missions)} steps planned")
            continue
        if event.type == "plan.finished":
            if planning["state"] == "running":
                # Ended before there was a plan: a goal we do not serve, or a failure.
                planning["state"] = "done" if event.status == "completed" else "failed"
            continue
        if event.type == "mission.started":
            state, detail = "running", None
        elif event.type == "mission.completed":
            state, detail = "done", event.summary or None
        elif event.type == "mission.failed":
            state, detail = "failed", "Could not finish this part"
        else:
            continue
        steps[event.mission_id] = {"label": event.label, "state": state, "detail": detail}
    return list(steps.values())


MAX_FINDINGS = 20
# How inroad-api names a run a person started by pressing a next step.
PRESSED = "suggestion"
_FINDING_FIELDS = ("kind", "name", "quote", "url", "why", "title", "org", "domain", "industry")


def found_so_far(status: str, events: list[Any]) -> list[dict[str, Any]]:
    """What a run has shown so far. A finished run saved its own; one that failed did not."""
    if status not in ("running", "failed"):
        return []
    return [item for e in events if e.type == "results.found" for item in e.items]


def _once(found: list[dict[str, Any]]) -> dict[tuple[Any, Any], dict[str, Any]]:
    first: dict[tuple[Any, Any], dict[str, Any]] = {}
    for item in found:
        shown = {k: item[k] for k in _FINDING_FIELDS if item.get(k)}
        first.setdefault((shown.get("name"), shown.get("quote")), shown)
    return first


async def findings(
    db: AsyncSession,
    *,
    user_id: uuid.UUID,
    goal_id: uuid.UUID,
    so_far: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """What the goal's newest research found, as its screens show it: each once, with its
    source. What a running plan has found `so_far` comes first; once saved, the saved one
    says it, since only that has the company's own site."""
    saved = await repository.latest_findings(
        db, user_id=user_id, goal_id=goal_id, agent=RESEARCH_SESSION.name
    )
    # The order is the first one's, the words are the last one's.
    shown = _once(so_far or []) | _once(saved)
    return list(shown.values())[:MAX_FINDINGS]


def _brief_text(brief: dict[str, Any]) -> str:
    parts = []
    for key, value in brief.items():
        if value in (None, "", [], False):
            continue
        shown = ", ".join(map(str, value)) if isinstance(value, list) else str(value)
        parts.append(f"{key}: {shown}" if value is not True else key)
    return " · ".join(parts)


def plan_ready(plan_id: Any, plan: Any, planned_by: str) -> PlanReady:
    """The plan as the person sees it before it runs."""
    return PlanReady(
        plan_id=str(plan_id),
        planned_by=planned_by,
        rationale=plan.rationale or "",
        missions=[
            {
                "id": m.id,
                "agent": m.agent,
                "label": CATALOG[m.agent].label,
                "brief": _brief_text(m.brief),
                "after": list(m.after),
            }
            for m in plan.missions
        ],
    )


SAVERS = ("match_saver", "founder_saver", "job_saver", "people_search", "industry_map")


def _job_search_line(plan: Any, results: dict[str, MissionResult]) -> str:
    """inroad-api's job search reports counts, not items."""
    by_agent = {m.agent: results[m.id] for m in plan.missions if m.id in results}
    saver, search = by_agent.get("job_saver"), by_agent.get("job_search")
    if saver is not None and not saver.failed and saver.extra.get("saved"):
        saved = saver.extra["saved"]
        noun = "company" if saved == 1 else "companies"
        return f"Saved {saved} {noun} to your goal. They show in Companies and Today."
    unfinished = search is None or search.failed or (saver is not None and saver.failed)
    if unfinished or (saver is None and search is not None and search.extra.get("candidates")):
        return "The job search did not finish this time. Try again in a moment."
    return "Nothing new fit your goal this time."


def _journey_line(plan: Any, results: dict[str, MissionResult]) -> str | None:
    """The line for a journey whose own search ran; None for the older plans."""
    by_agent = {m.agent: results.get(m.id) for m in plan.missions}
    for agent, done, stuck in (
        (
            "founder_saver",
            "{customers} customers saved. They show on your Customers page.",
            "The customer search did not finish this time. Try again in a moment.",
        ),
        (
            "people_search",
            "{people} people to meet found, {new} new. They show under People.",
            "The people search did not finish this time. Try again in a moment.",
        ),
        (
            "industry_map",
            "Your industry map is ready on Explore.",
            "Could not map the industry this time. Try again in a moment.",
        ),
    ):
        if agent not in by_agent:
            continue
        result = by_agent[agent]
        if result is None or result.failed:
            return stuck
        line = done.format(**result.extra)
        drafts = by_agent.get("outreach_handoff")
        if drafts is not None and not drafts.failed and drafts.extra.get("written"):
            line += f" {drafts.summary}."
        return line
    return None


def outcome_line(plan: Any, results: dict[str, MissionResult]) -> str:
    """What the plan actually did, for the person: saved, found but unfit, or nothing."""
    if any(m.agent == "job_search" for m in plan.missions):
        return _job_search_line(plan, results)
    if line := _journey_line(plan, results):
        return line
    saved = sum(
        len(results[m.id].items)
        for m in plan.missions
        if m.agent == "match_saver" and m.id in results
    )
    scouts = [m.id for m in plan.missions if m.agent.endswith("_scout")]
    found = len({i.get("domain") for s in scouts if s in results for i in results[s].items})
    down = sum(1 for s in scouts if s in results and results[s].failed)
    if scouts and down == len(scouts):
        return (
            "Our data source did not answer, so nothing could be concluded about the market "
            "this time. Try again in a moment."
        )
    note = " One data source did not answer, so this may be incomplete." if down else ""
    if saved:
        noun = "company" if saved == 1 else "companies"
        return (
            f"Saved {saved} {noun} to your goal. They are being researched "
            f"and will show in Companies and Today.{note}"
        )
    if found:
        return f"Found {found}, but none fit your goal well enough to save.{note}"
    return f"Nothing in our data matched this search.{note}"


# Grounded findings after which a review round is not worth another model call.
ENOUGH_FINDINGS = 3


def _session_results(plan: Any, results: dict[str, MissionResult]) -> list[MissionResult]:
    return [
        results[m.id] for m in plan.missions if m.agent == "research_session" and m.id in results
    ]


def _session_counts(plan: Any, results: dict[str, MissionResult]) -> str:
    done = _session_results(plan, results)
    nouns = (
        ("companies", "company", "companies"),
        ("people", "person", "people"),
        ("facts", "fact", "facts"),
    )
    parts = []
    for key, one, many in nouns:
        n = sum(r.extra.get(key, 0) for r in done)
        if n:
            parts.append(f"{n} {one if n == 1 else many}")
    return ", ".join(parts)


def _session_line(plan: Any, results: dict[str, MissionResult]) -> str:
    counts = _session_counts(plan, results)
    return f" Web research also found {counts}." if counts else ""


def _pressed_line(plan: Any, results: dict[str, MissionResult], status: str) -> str:
    if status == "failed":
        return "The research did not finish this time. Try again in a moment."
    counts = _session_counts(plan, results)
    return f"Found {counts}." if counts else "Nothing solid turned up for this step."


async def _past(
    db: AsyncSession, user_id: uuid.UUID, goal_id: uuid.UUID | None
) -> tuple[str, list[str]]:
    """What earlier runs of this goal did, and the objectives they already tried."""
    if goal_id is None:
        return "", []
    episodes = await memory_repository.goal_episodes(db, user_id=user_id, goal_id=goal_id, limit=5)
    earlier = [t for e in episodes for t in e.outcome.get("tried", [])]
    return "\n".join(f"- {e.summary}" for e in episodes[:3]), list(dict.fromkeys(earlier))


@observed_step("agent", "review_rounds", output=lambda plan: {"missions": len(plan.missions)})
async def _more_rounds(
    db: AsyncSession,
    *,
    plan: Any,
    results: dict[str, MissionResult],
    tried: list[str],
    plan_id: uuid.UUID,
    ctx: MissionContext,
    emitter: Emitter,
    keys: Any,
    past: str,
) -> Any:
    """Review rounds: while little grounded came back and the allowance lasts, ask for new
    objectives, knowing what was tried, and run them as sessions beside the finished ones."""
    budget: RunBudget = ctx.budget
    for _ in range(MAX_ROUNDS - 1):
        done = _session_results(plan, results)
        if not done or sum(len(r.items) for r in done) >= ENOUGH_FINDINGS:
            break
        if budget.expired() or budget.sessions <= 0 or budget.web_down:
            break
        if await repository.is_cancelled(db, user_id=ctx.user_id, plan_id=plan_id):
            break
        found = "; ".join(r.summary for r in done)
        more = await sessions.propose(
            ctx.user_id, ctx.goal, ctx.profile, keys, tried=tried, past=f"{past}\n- {found}"
        )
        extra = sessions.round_plan(plan, more)
        if extra is None:
            break
        tried += [m.brief["objective"] for m in extra.missions]
        plan = plan.model_copy(update={"missions": [*plan.missions, *extra.missions]})
        results.update(await run_plan(db, plan_id=plan_id, plan=extra, ctx=ctx, emitter=emitter))
    return plan


async def _next_steps(
    user_id: uuid.UUID,
    goal: dict[str, Any],
    keys: Any,
    plan: Any,
    results: dict[str, MissionResult],
    tried: list[str],
) -> list[dict[str, Any]]:
    found = [
        f"{i['kind']}: {i['name']}" + (f" ({i['why']})" if i.get("why") else "")
        for r in _session_results(plan, results)
        for i in r.items
    ]
    suggested = await sessions.suggest(user_id, goal, keys, found=found, tried=tried)
    return [s.model_dump() for s in suggested]


class SearchAlreadyRunning(Exception):
    """Another search for this goal holds the match run; this plan stops."""


class GoalCannotSearch(Exception):
    """inroad-api refused a search on this goal; `message` says why."""

    def __init__(self, code: str = "") -> None:
        super().__init__(code)
        self.message = _CANNOT_SEARCH.get(
            code, "This goal can't run a search now. Resume it on the goal page, then try again."
        )


_CANNOT_SEARCH = {
    "founder_product_incomplete": (
        "Add your product, who it is for and where you sell on the goal, then try again."
    ),
}
# Journeys whose own search inroad-api runs, and agents opens a run for.
_OPENS_RUNS = ("job_seeker", "founder", "meet_people")


class NotServed(Exception):
    """A goal we refuse outright; the limit says it to the person."""

    def __init__(self, limit: Limit) -> None:
        super().__init__(limit.say)
        self.limit = limit


class PlanCancelled(Exception):
    """The goal changed while this plan was being planned."""


async def _open_search(
    db: AsyncSession,
    api: InroadApi,
    *,
    user_id: uuid.UUID,
    plan_id: uuid.UUID,
    goal_id: uuid.UUID,
    journey: str,
    trigger: str,
) -> uuid.UUID | None:
    """A run in inroad-api for a search agents was asked to start, so it runs
    the journey's own search and saves where the web reads. None when inroad-api
    has no such route or cannot open one now: the older playbook runs instead."""
    try:
        if journey == "founder":
            run_id = await api.open_founder_run(user_id, goal_id)
        elif journey == "meet_people":
            # A day's review looks further, not at the same people again.
            run_id = await api.open_meet_people_run(
                user_id, goal_id, find_more=trigger == "daily_review"
            )
        else:
            run_id = await api.open_job_search_run(user_id, goal_id)
    except ConnectorUnavailable as exc:
        if exc.status == 409:
            raise SearchAlreadyRunning from exc
        if exc.status == 422:
            raise GoalCannotSearch(exc.code) from exc
        logger.warning(
            "plan.search_run_unavailable", extra={"extra_fields": {"status": exc.status}}
        )
        return None
    # inroad-api hands back its running run, so another plan may already hold it.
    claimed = await repository.claim_api_run(db, user_id=user_id, plan_id=plan_id, run_id=run_id)
    await db.commit()
    if not claimed:
        raise SearchAlreadyRunning
    return run_id


def outcome_of(
    results: dict[str, MissionResult], saver_ids: set[str], source_ids: set[str] | None = None
) -> tuple[str, str | None]:
    """A plan whose missions all failed, whose data sources all failed, or whose save
    failed, did not work."""
    if not results or all(r.failed for r in results.values()):
        return "failed", "missions_failed"
    sources = [results[k] for k in source_ids or () if k in results]
    if sources and all(r.failed for r in sources):
        return "failed", "source_failed"
    if any(results[k].failed for k in saver_ids if k in results):
        return "failed", "save_failed"
    return "completed", None


async def _quietly(step: str, fn: Any) -> None:
    """Each clean-up step on its own: one failing never skips the rest."""
    try:
        await fn()
    except Exception as exc:  # noqa: BLE001 - logged; the stale-run sweeps are the backstop
        logger.warning(f"plan.cleanup_failed.{step}", extra={"extra_fields": exception_fields(exc)})


@observed_job(
    "goal_run",
    lambda a: JobSpec(
        user_id=a["user_id"],
        thread_kind="plan",
        thread_id=str(a["plan_id"]),
        plan_id=a["plan_id"],
        input={"request": a["request"]},
        parent_thread_id=a["parent_thread_id"],
    ),
    result=lambda status: "plan_failed" if status == "failed" else None,
)
async def execute(
    db: AsyncSession,
    log: EventLog,
    *,
    plan_id: uuid.UUID,
    user_id: uuid.UUID,
    capability: str | None = None,
    request: str | None = None,
    parent_thread_id: str | None = None,
) -> str:
    """Runs one plan end to end and returns its final status.
    `parent_thread_id` is the chat that started it, for observability only."""
    row = await repository.get_plan(db, user_id=user_id, plan_id=plan_id)
    if row is None or row.status != "pending":
        return "skipped"
    api_run_id, goal_id, trigger = row.api_run_id, row.goal_id, row.trigger
    emitter = Emitter(log, stream_key(plan_id))
    tools = build_tools(capability)
    status: str = "failed"
    error_code: str | None = "plan_error"
    outcome = "This work stopped with an error. Try again in a moment."
    try:
        pack = await builder.build(db, tools.api, user_id)
        goal = pack.goal(goal_id)
        if goal is None:
            error_code = "goal_not_found"
            raise LookupError("goal not found")
        journey = str(goal.get("journey") or "")
        annotate_job(journey=journey, goal_id=goal_id, goal_title=goal.get("title"))
        if api_run_id is None and request is None and journey in _OPENS_RUNS and goal_id:
            api_run_id = await _open_search(
                db,
                tools.api,
                user_id=user_id,
                plan_id=plan_id,
                goal_id=goal_id,
                journey=journey,
                trigger=trigger,
            )
        past, tried = await _past(db, user_id, goal_id)
        pressed = (
            trigger == PRESSED
            and settings.research_sessions_enabled
            and request is not None
            and len(request) >= 8
        )
        limit: Limit | None = None
        if journey == GENERAL:
            made = await plan_journey(
                user_id, goal, pack.profile, tools.keys, tried=tried, past=past, request=request
            )
            limit = made.limit
            if limit is not None:
                # Only the kind of help, never the goal's words: how we see what people ask for.
                logger.info(
                    "journey.unserved",
                    extra={"extra_fields": {"need": made.need, "plan_id": str(plan_id)}},
                )
            if made.plan is None:
                raise NotServed(made.limit or LIMITS["harm"])
            plan, planner, goal = made.plan, made.planner, made.goal
            tried += made.tried
        elif pressed:
            # The step is the whole plan. Planning around it took two model calls before the
            # first search, and ran the goal's own search again; a review round still follows
            # when little comes back.
            objective = str(request)[:300]
            tried.append(objective)
            plan = validate_plan(PlanSpec(missions=sessions.session_missions([objective])))
            planner = "next_step"
        else:
            plan, planner = await make_plan(
                user_id,
                goal,
                pack.profile,
                tools.keys,
                request=request,
                handed_off=api_run_id is not None,
            )
            if settings.research_sessions_enabled:
                asked = [request[:300]] if request and len(request) >= 8 else []
                proposed = await sessions.propose(
                    user_id,
                    goal,
                    pack.profile,
                    tools.keys,
                    tried=[*tried, *asked],
                    past=past,
                    request=request,
                )
                chosen = (asked + proposed)[: sessions.MAX_OBJECTIVES]
                tried += chosen
                plan = validate_plan(sessions.with_sessions(plan, chosen), allow_handoff_only=True)
        budget = RunBudget()
        if not await repository.start_plan(
            db, user_id=user_id, plan_id=plan_id, plan=plan, planner=planner
        ):
            raise PlanCancelled
        await db.commit()
        await emitter.emit(plan_ready(plan_id, plan, planner))
        ctx = MissionContext(
            user_id=user_id,
            goal=goal,
            profile=pack.profile,
            saved_domains=pack.saved_domains,
            sourcing=tools.sourcing,
            api=tools.api,
            run_id=api_run_id,
            plan_id=plan_id,
            redis=log.redis,
            keys=tools.keys,
            budget=budget,
        )
        results = await run_plan(db, plan_id=plan_id, plan=plan, ctx=ctx, emitter=emitter)
        if settings.research_sessions_enabled:
            plan = await _more_rounds(
                db,
                plan=plan,
                results=results,
                tried=tried,
                plan_id=plan_id,
                ctx=ctx,
                emitter=emitter,
                keys=tools.keys,
                past=past,
            )
        if journey == GENERAL:
            # Its parts stand alone: one that fails does not undo what the others found.
            status, error_code = outcome_of(results, set())
            told = general_line(plan, results, limit) + _session_line(plan, results)
            outcome = told.strip() or "Nothing solid turned up this time. Research again later."
        elif pressed:
            status, error_code = outcome_of(results, set())
            outcome = _pressed_line(plan, results, status)
        else:
            status, error_code = outcome_of(
                results,
                {m.id for m in plan.missions if m.agent in SAVERS},
                {m.id for m in plan.missions if m.agent.endswith("_scout")},
            )
            outcome = outcome_line(plan, results) + _session_line(plan, results)
        if budget.web_down:
            outcome += " Live web search was not available, so this run used our own data only."
        elif budget.web_failed:
            outcome += " Some live web searches failed, so this run may have found less than usual."
        summaries = {k: r.summary for k, r in results.items()}
        next_steps = (
            await _next_steps(user_id, goal, tools.keys, plan, results, tried)
            if settings.research_sessions_enabled
            else []
        )
        if await repository.is_cancelled(db, user_id=user_id, plan_id=plan_id):
            # The goal changed: what this run learned and suggests is about the old goal.
            raise PlanCancelled
        await memory_repository.add_episode(
            db,
            user_id=user_id,
            goal_id=goal_id,
            plan_id=plan_id,
            summary="; ".join(f"{k}: {v}" for k, v in summaries.items()),
            outcome={
                "status": status,
                **summaries,
                "tried": tried[-30:],
                "suggestions": next_steps,
            },
        )
    except NotServed as exc:
        status, error_code = "completed", None
        outcome = exc.limit.say
    except PlanCancelled:
        status, error_code = "cancelled", "goal_changed"
        outcome = "The goal changed, so this run stopped and a new one started."
    except SearchAlreadyRunning:
        status, error_code = "cancelled", "search_running"
        outcome = "A search for this goal is already running. Its companies show when it ends."
    except GoalCannotSearch as exc:
        error_code = "goal_cannot_search"
        outcome = exc.message
    except Exception as exc:  # noqa: BLE001 - recorded on the plan and the run
        logger.warning("plan.failed", extra={"extra_fields": exception_fields(exc)})
        # A failed statement aborts the session; without this every write below fails too.
        await _quietly("rollback", db.rollback)
    finally:

        async def end() -> None:
            await repository.end_plan(
                db, user_id=user_id, plan_id=plan_id, status=status, error_code=error_code
            )
            await db.commit()

        await _quietly("end_plan", end)
        if api_run_id is not None:
            run_id = api_run_id
            await _quietly(
                "finish_run",
                lambda: tools.api.finish_run(run_id, user_id, status, error_code),
            )
        await _quietly(
            "emit",
            lambda: emitter.emit(
                PlanFinished(plan_id=str(plan_id), status=status, summary=outcome)
            ),
        )
        await _quietly("close", tools.aclose)
    return status
