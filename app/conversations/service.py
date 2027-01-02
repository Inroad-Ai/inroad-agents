"""One Ask Introlee turn: build the person's context, run the Concierge graph on
their thread, and emit every step as a live event. Approvals are carried out
here once the person says yes."""

from __future__ import annotations

import json
import logging
import uuid
from datetime import date
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage

from app.agents.concierge.files import MAX_FILES, outline
from app.agents.concierge.graph import MAX_STEPS, build_graph
from app.agents.concierge.tools import TurnDeps, build_tools
from app.agents.concierge.workspace import make_changes
from app.connectors.base import ConnectorUnavailable
from app.connectors.inroad_api.tools import SendRefused
from app.context import builder
from app.conversations import approvals
from app.conversations import repository as conversations_repository
from app.conversations.locks import thread_lock
from app.conversations.summary import MAX_CHARS, summarize
from app.core.database import async_session_factory
from app.core.deps import build_tools as build_connectors
from app.core.logging import exception_fields
from app.llm.errors import key_rejected, rate_limited
from app.llm.factory import build_chat_model
from app.llm.output import answered_by, text_of
from app.llm.registry import LLMNotConfigured, resolve
from app.llm.roles import AgentRole
from app.memory import repository as memory_repository
from app.observability.context import annotate_job
from app.observability.recorder import JobSpec, observed_job
from app.projects import service as projects_service
from app.prompts.loader import load_prompt
from app.runs import service as runs_service
from app.streaming.emitter import Emitter
from app.streaming.events import (
    BlockEvent,
    ErrorEvent,
    TurnCompleted,
    TurnStarted,
    WorkflowStarted,
)

logger = logging.getLogger(__name__)


def error_code_for(exc: BaseException) -> str:
    """inroad-api answers 409 when the person's own key for this role was
    rejected earlier: they must fix it in Integrations, not retry."""
    if isinstance(exc, ConnectorUnavailable) and exc.status == 409:
        return "llm_user_key_rejected"
    if rate_limited(exc):
        return "llm_rate_limited"
    return "turn_failed"


def stream_key(thread_id: str, turn_id: str) -> str:
    """A turn's stream is keyed by its thread too, so a replay authorised for
    one thread can never read another thread's turn."""
    return f"turn:{thread_id}:{turn_id}"


def _system_prompt(
    pack: builder.ContextPack,
    episodes: list[str],
    earlier: list[str] | None = None,
    focus_goal_id: str | None = None,
    viewing: dict[str, Any] | None = None,
    files: list[dict[str, Any]] | None = None,
    attached: set[str] | None = None,
) -> str:
    goal = pack.goal(focus_goal_id) if focus_goal_id else None
    focus = (
        f"{goal.get('title')} (id {goal['id']}, {goal.get('journey')})"
        if goal
        else "no goal in particular"
    )
    goals = [
        {
            **{k: g.get(k) for k in ("id", "journey", "title", "status", "priority")},
            # What each goal looks for: the product, who to meet, the industry.
            "intent": json.dumps(g.get("intent") or {})[:600],
        }
        for g in pack.goals
    ]
    listed = [
        {
            "id": f["ref"],
            **{k: f[k] for k in ("name", "kind", "outline", "note") if f[k]},
            **({"attached": "to this message"} if f["upload_id"] in (attached or ()) else {}),
        }
        for f in files or []
    ]
    return load_prompt(
        "concierge",
        files="\n".join(json.dumps(f, ensure_ascii=False) for f in listed) or "none",
        focus=focus,
        viewing=json.dumps(viewing) if viewing else "none in particular",
        goals=json.dumps(goals) or "none yet",
        profile=json.dumps(pack.profile) or "none yet",
        readiness=json.dumps(pack.readiness) if pack.readiness else "not measured",
        facts=json.dumps([{k: f[k] for k in ("section", "key", "value")} for f in pack.facts])
        or "none yet",
        episodes="\n".join(f"- {e}" for e in episodes) or "none yet",
        earlier="\n".join(f"- {e[:MAX_CHARS]}" for e in earlier or []) or "none yet",
        saved=", ".join(sorted(pack.saved_domains)[:30]) or "none yet",
        today=date.today().isoformat(),
    ).text


@observed_job(
    "chat_turn",
    lambda a: JobSpec(
        user_id=a["user_id"],
        thread_kind="chat",
        thread_id=a["thread_id"],
        turn_id=a["turn_id"],
        input={"text": a["text"], "goal_id": a["goal_id"]},
        goal_id=a["goal_id"],
    ),
)
async def run_turn(
    state: Any,
    *,
    user_id: uuid.UUID,
    thread_id: str,
    turn_id: str,
    text: str,
    capability: str | None = None,
    goal_id: uuid.UUID | None = None,
    viewing: dict[str, Any] | None = None,
    files: list[dict[str, Any]] | None = None,
) -> None:
    emitter = Emitter(state.event_log, stream_key(thread_id, turn_id))
    await emitter.emit(TurnStarted(turn_id=turn_id))
    async with thread_lock(state.redis, thread_id) as free:
        if not free:
            await emitter.emit(ErrorEvent(code="thread_busy"))
            return
        messages = await _run_turn(
            state,
            emitter,
            user_id,
            thread_id,
            text,
            capability,
            str(goal_id) if goal_id else None,
            viewing,
            files or [],
        )
        if messages:
            turn = sum(isinstance(m, HumanMessage) for m in messages)
            await _keep_cards_safely(
                state, user_id, thread_id, stream_key(thread_id, turn_id), turn
            )
    if messages:
        await _remember_thread(user_id, thread_id, capability, messages)


async def _run_turn(
    state: Any,
    emitter: Emitter,
    user_id: uuid.UUID,
    thread_id: str,
    text: str,
    capability: str | None,
    focus_goal_id: str | None = None,
    viewing: dict[str, Any] | None = None,
    attached: list[dict[str, Any]] | None = None,
) -> list[Any] | None:
    """The turn's messages when it completed, else None."""
    connectors = build_connectors(capability)
    choice = None
    try:
        async with async_session_factory() as db:
            files = await _keep_files(db, user_id, thread_id, attached or [])
            if files is None:
                await emitter.emit(ErrorEvent(code="too_many_files"))
                return None
            pack = await builder.build(db, connectors.api, user_id)
            if focus_goal_id and (focus := pack.goal(focus_goal_id)):
                annotate_job(goal_title=focus.get("title"))
            episodes = [
                e.summary for e in await memory_repository.recent_episodes(db, user_id=user_id)
            ]
            earlier = await conversations_repository.recent_summaries(
                db, user_id=user_id, exclude_thread=thread_id
            )
            choice = await resolve(user_id, AgentRole.CONCIERGE, connectors.keys)
            deps = TurnDeps(
                user_id=user_id,
                db=db,
                redis=state.redis,
                tools=connectors,
                pack=pack,
                emitter=emitter,
                focus_goal_id=focus_goal_id,
                viewing=viewing,
                said=text,
                thread_id=thread_id,
                files=files,
            )
            graph = build_graph(
                build_chat_model(choice),
                build_tools(deps),
                state.checkpointer,
                emitter,
                _system_prompt(
                    pack,
                    episodes,
                    earlier,
                    focus_goal_id,
                    viewing,
                    files,
                    {f["id"] for f in attached or []},
                ),
                seen=deps.seen,
            )
            final = await graph.ainvoke(
                {"messages": [HumanMessage(text, additional_kwargs=_names(attached or []))]},
                {"configurable": {"thread_id": thread_id}, "recursion_limit": MAX_STEPS},
            )
            messages: list[Any] = final["messages"]
            await emitter.emit(TurnCompleted(usage={"model": answered_by(messages[-1], choice)}))
    except LLMNotConfigured:
        await emitter.emit(ErrorEvent(code="llm_not_configured"))
        return None
    except Exception as exc:  # noqa: BLE001 - the person sees a generic error event
        logger.warning("turn.failed", extra={"extra_fields": exception_fields(exc)})
        code = error_code_for(exc)
        if choice is not None and choice.source == "user" and key_rejected(exc):
            # Mark it invalid in inroad-api, as outreach drafts do; never retry on ours.
            code = "llm_user_key_rejected"
            try:
                await connectors.api.key_rejected(user_id, AgentRole.CONCIERGE.value)
            except Exception as mark_exc:  # noqa: BLE001
                logger.warning(
                    "turn.key_mark_failed", extra={"extra_fields": exception_fields(mark_exc)}
                )
        await emitter.emit(ErrorEvent(code=code))
        return None
    finally:
        await connectors.aclose()
    return messages


def _names(attached: list[dict[str, Any]]) -> dict[str, Any]:
    """Kept on the message for the reopened thread; no provider is sent it."""
    return {"files": [f["name"] for f in attached]} if attached else {}


async def _keep_files(
    db: Any, user_id: uuid.UUID, thread_id: str, attached: list[dict[str, Any]]
) -> list[dict[str, Any]] | None:
    """Every file of the thread, with the new ones saved first, whatever becomes of the
    turn. None when it would hold too many."""
    held = await conversations_repository.files_for(db, user_id=user_id, thread_id=thread_id)
    known = {f["upload_id"] for f in held}
    new = [{**f, "outline": outline(f)} for f in attached if f["id"] not in known]
    if not new:
        return held
    if len(held) + len(new) > MAX_FILES:
        return None
    await conversations_repository.keep_files(db, user_id=user_id, thread_id=thread_id, files=new)
    await db.commit()
    return await conversations_repository.files_for(db, user_id=user_id, thread_id=thread_id)


@observed_job(
    "chat_summary",
    lambda a: JobSpec(user_id=a["user_id"], thread_kind="chat", thread_id=a["thread_id"]),
)
async def _remember_thread(
    user_id: uuid.UUID, thread_id: str, capability: str | None, messages: list[Any]
) -> None:
    """Keep a short summary of the thread for later chats. Runs after the turn
    completed and the thread lock is released, so the person never waits on
    it and can reply at once; a failure only skips it."""
    connectors = build_connectors(capability)
    try:
        reader = await resolve(user_id, AgentRole.READER, connectors.keys)
        summary = await summarize(build_chat_model(reader), messages)
        if summary:
            async with async_session_factory() as db:
                await conversations_repository.set_summary(
                    db, user_id=user_id, thread_id=thread_id, summary=summary
                )
                await db.commit()
    except Exception as exc:  # noqa: BLE001
        logger.warning("turn.summary_failed", extra={"extra_fields": exception_fields(exc)})
    finally:
        await connectors.aclose()


@observed_job(
    "approval_decided",
    lambda a: JobSpec(
        user_id=a["user_id"],
        thread_kind="chat",
        thread_id=a["thread_id"],
        turn_id=a["turn_id"],
        approval_id=a["approval_id"],
        input={"approve": a["approve"]},
    ),
)
async def resume(
    state: Any,
    *,
    user_id: uuid.UUID,
    thread_id: str,
    turn_id: str,
    approval_id: str,
    approve: bool,
    capability: str | None = None,
) -> None:
    emitter = Emitter(state.event_log, stream_key(thread_id, turn_id))
    await emitter.emit(TurnStarted(turn_id=turn_id))
    async with thread_lock(state.redis, thread_id) as free:
        if not free:
            await emitter.emit(ErrorEvent(code="thread_busy"))
            return
        await _resume(state, emitter, user_id, thread_id, approval_id, approve, capability)


async def _resume(
    state: Any,
    emitter: Emitter,
    user_id: uuid.UUID,
    thread_id: str,
    approval_id: str,
    approve: bool,
    capability: str | None,
) -> None:
    connectors = build_connectors(capability)
    try:
        approval = await approvals.take(state.redis, user_id=user_id, approval_id=approval_id)
        if approval is None:
            await emitter.emit(ErrorEvent(code="approval_not_found"))
            return
        kind, payload = approval["kind"], approval["payload"]
        async with async_session_factory() as db:
            note = await _carry_out(
                db, state, emitter, connectors, user_id, kind, payload, approve, capability
            )
            turn = await conversations_repository.decide_card(
                db,
                user_id=user_id,
                thread_id=thread_id,
                approval_id=approval_id,
                decision="approve" if approve else "reject",
            )
            if turn is not None:
                await keep_cards(
                    db,
                    state.event_log,
                    user_id=user_id,
                    thread_id=thread_id,
                    key=emitter.stream_key,
                    after=turn,
                )
            await db.commit()
        await emitter.emit(BlockEvent(block={"kind": "text", "text": note}))
        # The thread remembers the decision, so the next turn knows it.
        graph = build_graph_for_notes(state)
        await graph.aupdate_state(
            {"configurable": {"thread_id": thread_id}}, {"messages": [AIMessage(note)]}
        )
        await emitter.emit(TurnCompleted(usage={}))
    except Exception as exc:  # noqa: BLE001
        logger.warning("resume.failed", extra={"extra_fields": exception_fields(exc)})
        await emitter.emit(ErrorEvent(code="resume_failed"))
    finally:
        await connectors.aclose()


# Why a goal could not be added, in the person's terms; inroad-api's code picks the line.
GOAL_REFUSALS = {
    "goal_limit_reached": "I could not add it: you have as many active goals as you can. "
    "Pause or finish one, then ask again.",
    "goal_duplicate": "You already have a goal like this one, so I did not add another.",
}

# Why a send was refused, in the person's terms; inroad-api's code picks the line.
SEND_REFUSALS = {
    "gmail_not_connected": "your Gmail isn't connected yet (Settings, Integrations).",
    "person_has_no_email": "there is no email address for them yet.",
    "recipient_do_not_contact": "they are on your do-not-contact list.",
    "send_cap_reached": "you reached today's sending limit.",
    "contact_window_active": "you emailed them from another goal recently.",
    "person_outreach_closed": "they are marked closed.",
    "outreach_already_sent": "it was already sent.",
    "previous_message_not_sent": "the earlier message was never sent.",
}


async def _send_or_keep(
    connectors: Any, user_id: uuid.UUID, payload: dict[str, Any], approve: bool
) -> str:
    """Approve sends the approved text word for word; Not now keeps a first
    message in Review and skips a follow-up."""
    name = payload.get("person_name") or "them"
    first = payload.get("sequence_index", 0) == 0
    if not approve and payload.get("in_review"):
        return "Okay, not sent. It stays in Review."
    if not approve:
        if not first:
            return f"Okay, no follow-up to {name} for now."
        await connectors.api.save_person_draft(
            user_id, payload["goal_id"], payload["person_id"], payload["subject"], payload["body"]
        )
        return "Kept in Review. Open Messages, then Review, to edit or send it. Nothing was sent."
    try:
        await connectors.api.send_message(
            user_id,
            payload["goal_id"],
            payload["person_id"],
            sequence_index=payload.get("sequence_index", 0),
            subject=payload["subject"],
            body=payload["body"],
        )
    except SendRefused as exc:
        why = SEND_REFUSALS.get(exc.code, "Introlee could not send it.")
        return f"Not sent: {why} It waits in Review, so you can send it there once that's fixed."
    return (
        f"Sent to {name} from your Gmail. If there's no reply in 7 days, I'll ask you"
        " before sending a follow-up."
    )


def build_graph_for_notes(state: Any) -> Any:
    """The same graph shape, only to write a note into the thread's state."""
    from langgraph.graph import START, MessagesState, StateGraph

    graph = StateGraph(MessagesState)
    graph.add_node("agent", lambda s: {})
    graph.add_edge(START, "agent")
    return graph.compile(checkpointer=state.checkpointer)


async def _carry_out(
    db: Any,
    state: Any,
    emitter: Emitter,
    connectors: Any,
    user_id: uuid.UUID,
    kind: str,
    payload: dict[str, Any],
    approve: bool,
    capability: str | None = None,
) -> str:
    if kind == "remember_fact":
        fact = await memory_repository.decide(
            db, user_id=user_id, fact_id=uuid.UUID(payload["fact_id"]), confirm=approve
        )
        if fact is None:
            return "That fact was already decided."
        return f"Remembered: {fact.key}." if approve else "Okay, I won't remember that."
    if kind == "send_message":
        return await _send_or_keep(connectors, user_id, payload, approve)
    if not approve:
        return "Okay, I left that as it was."
    if kind == "create_goal":
        # The goal's intent is filled from the profile (job seeker) or the product
        # page (founder) in inroad-api; a chat line can't stand in for either.
        try:
            goal = await connectors.api.create_goal(
                user_id,
                journey=payload["journey"],
                title=payload["title"],
                intent=payload.get("intent") or {},
            )
        except ConnectorUnavailable as exc:
            if exc.code in GOAL_REFUSALS:
                return GOAL_REFUSALS[exc.code]
            raise
        if payload["journey"] == "meet_people":
            return f'Added the goal "{goal["title"]}". The first search has started.'
        if payload["journey"] == "founder":
            return (
                f'Added the goal "{goal["title"]}". Fill in your product and who buys it '
                "on the goal page, and I'll start looking."
            )
        return f'Added the goal "{goal["title"]}".'
    if kind == "update_goal":
        try:
            goal = await connectors.api.update_goal(
                user_id,
                payload["goal_id"],
                title=payload.get("title"),
                target_roles=payload.get("target_roles"),
                status=payload.get("status"),
            )
        except ConnectorUnavailable as exc:
            if exc.code in GOAL_REFUSALS:
                return GOAL_REFUSALS[exc.code]
            raise
        if "title" not in payload and "target_roles" not in payload:
            done = {"paused": "Paused", "active": "Resumed", "finished": "Finished"}
            return f'{done[payload["status"]]} the goal "{goal["title"]}".'
        return f'Changed your goal to "{goal["title"]}".'
    if kind == "update_preferences":
        await connectors.api.update_search_preferences(user_id, payload["changes"])
        return "Saved your search preferences. Your job searches will use them."
    if kind == "update_profile_details":
        await connectors.api.update_profile_details(user_id, payload["changes"])
        return "Saved to your profile."
    if kind == "accept_found_details":
        await connectors.api.accept_profile_details(user_id, payload["ids"])
        return "Added to your profile."
    if kind == "workspace_change":
        return await make_changes(connectors.api, user_id, payload)
    if kind == "save_companies":
        await connectors.api.save_matches(user_id, payload["goal_id"], payload["matches"], None)
        return f"Saved {', '.join(m['domain'] for m in payload['matches'])} to your goal."
    if kind == "reorder_goals":
        await connectors.api.reorder_goals(user_id, payload["goal_ids"])
        return "Goal order updated."
    if kind == "start_plan":
        plan_id = await runs_service.start(
            db,
            state.arq,
            user_id=user_id,
            goal_id=uuid.UUID(payload["goal_id"]),
            run_id=None,
            trigger="ask_inroad",
            capability=capability,
            request=payload.get("request"),
        )
        await emitter.emit(
            WorkflowStarted(
                plan_id=str(plan_id),
                goal_id=payload["goal_id"],
                summary="Working on your goal",
            )
        )
        return "Started. Each step shows below as it runs, and the result at the end."
    if kind == "save_draft":
        await connectors.api.save_person_draft(
            user_id,
            payload["goal_id"],
            payload["person_id"],
            payload["subject"],
            payload["body"],
        )
        return "Kept in Review. Open Messages, then Review, to read and send it. Nothing was sent."
    if kind == "start_project":
        goal = next(
            (
                g
                for g in (await connectors.api.context(user_id)).get("goals", [])
                if str(g["id"]) == payload["goal_id"]
            ),
            None,
        )
        if goal is None:
            return "That goal is gone, so I didn't start the project."
        project = await projects_service.create(
            db,
            state.arq,
            state.redis,
            user_id=user_id,
            goal=goal,
            request=payload["request"],
            capability=capability,
        )
        await emitter.emit(
            BlockEvent(
                block={"kind": "project", "projectId": str(project.id), "name": project.name}
            )
        )
        return (
            "Project started. It finds companies, researches them, finds the right person "
            "and drafts a message to each. Drafts go to Review, or are sent for you if you "
            "chose automatic sending."
        )
    return "Nothing to do."


async def history(
    checkpointer: Any,
    thread_id: str,
    cards: list[dict[str, Any]] | None = None,
    live_approvals: set[str] | None = None,
) -> list[dict[str, Any]]:
    saved = await checkpointer.aget_tuple({"configurable": {"thread_id": thread_id}})
    messages = saved.checkpoint["channel_values"].get("messages", []) if saved else []
    return history_items(messages, cards or [], live_approvals or set())


def history_items(
    messages: list[Any], cards: list[dict[str, Any]], live_approvals: set[str]
) -> list[dict[str, Any]]:
    """The thread as the person saw it: their messages, the answers and the
    cards each answer showed, not the tool calls and results in between."""
    turns: list[list[dict[str, Any]]] = [[]]
    for m in messages:
        text = text_of(m).strip()
        if isinstance(m, HumanMessage):
            files = m.additional_kwargs.get("files") or []
            turns.append([{"role": "user", "text": text, "files": files}] if text else [])
        elif isinstance(m, AIMessage) and text:
            turns[-1].append({"role": "assistant", "text": text, "cards": []})
    for card in cards:
        after = card.get("after", 0)
        if not 0 <= after < len(turns):
            continue
        answers = [i for i in turns[after] if i["role"] == "assistant"]
        if not answers:
            answers = [{"role": "assistant", "text": "", "cards": []}]
            turns[after].append(answers[0])
        answers[-1]["cards"].append(_shown(card, live_approvals))
    return [item for turn in turns for item in turn]


def _shown(card: dict[str, Any], live_approvals: set[str]) -> dict[str, Any]:
    event = dict(card["event"])
    approval_id = event.get("approval_id")
    if approval_id:
        if card.get("decided"):
            event["decided"] = card["decided"]
        elif approval_id not in live_approvals:
            event["decided"] = "expired"
    return event


async def keep_cards(
    db: Any, event_log: Any, *, user_id: uuid.UUID, thread_id: str, key: str, after: int
) -> None:
    """Keeps the turn's draft, item and approval cards with the thread; text
    is already in the thread's messages."""
    cards = []
    for event in await event_log.read_after(key, 0):
        if event.type == "block" and event.block.get("kind") != "text":
            cards.append({"after": after, "event": {"type": "block", "block": event.block}})
        elif event.type == "approval.required":
            cards.append(
                {
                    "after": after,
                    "event": {
                        "type": event.type,
                        "approval_id": event.approval_id,
                        "block": event.block,
                    },
                }
            )
    await conversations_repository.add_cards(db, user_id=user_id, thread_id=thread_id, cards=cards)


async def _keep_cards_safely(
    state: Any, user_id: uuid.UUID, thread_id: str, key: str, after: int
) -> None:
    try:
        async with async_session_factory() as db:
            await keep_cards(
                db, state.event_log, user_id=user_id, thread_id=thread_id, key=key, after=after
            )
            await db.commit()
    except Exception as exc:  # noqa: BLE001 - losing a card must not fail the turn
        logger.warning("turn.cards_failed", extra={"extra_fields": exception_fields(exc)})
