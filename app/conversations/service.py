"""One Ask Inroad turn: build the person's context, run the Concierge graph on
their thread, and emit every step as a live event. Approvals are carried out
here once the person says yes."""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage

from app.agents.concierge.graph import MAX_STEPS, build_graph
from app.agents.concierge.tools import TurnDeps, build_tools
from app.context import builder
from app.conversations import approvals
from app.core.database import async_session_factory
from app.core.deps import build_tools as build_connectors
from app.core.logging import exception_fields
from app.llm.factory import build_chat_model
from app.llm.registry import LLMNotConfigured, resolve
from app.llm.roles import AgentRole
from app.memory import repository as memory_repository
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


def stream_key(thread_id: str, turn_id: str) -> str:
    """A turn's stream is keyed by its thread too, so a replay authorised for
    one thread can never read another thread's turn."""
    return f"turn:{thread_id}:{turn_id}"


def _system_prompt(pack: builder.ContextPack, episodes: list[str]) -> str:
    goals = [
        {k: g.get(k) for k in ("id", "journey", "title", "status", "priority")} for g in pack.goals
    ]
    return load_prompt(
        "concierge",
        goals=json.dumps(goals) or "none yet",
        profile=json.dumps(pack.profile) or "none yet",
        facts=json.dumps([{k: f[k] for k in ("section", "key", "value")} for f in pack.facts])
        or "none yet",
        episodes="\n".join(episodes) or "none yet",
    ).text


async def run_turn(
    state: Any, *, user_id: uuid.UUID, thread_id: str, turn_id: str, text: str
) -> None:
    emitter = Emitter(state.event_log, stream_key(thread_id, turn_id))
    await emitter.emit(TurnStarted(turn_id=turn_id))
    connectors = build_connectors()
    try:
        async with async_session_factory() as db:
            pack = await builder.build(db, connectors.api, user_id)
            episodes = [
                e.summary for e in await memory_repository.recent_episodes(db, user_id=user_id)
            ]
            choice = await resolve(user_id, AgentRole.CONCIERGE, connectors.keys)
            deps = TurnDeps(
                user_id=user_id,
                db=db,
                redis=state.redis,
                tools=connectors,
                pack=pack,
                emitter=emitter,
            )
            graph = build_graph(
                build_chat_model(choice),
                build_tools(deps),
                state.checkpointer,
                emitter,
                _system_prompt(pack, episodes),
            )
            await graph.ainvoke(
                {"messages": [HumanMessage(text)]},
                {"configurable": {"thread_id": thread_id}, "recursion_limit": MAX_STEPS},
            )
        await emitter.emit(TurnCompleted(usage={"model": f"{choice.provider}:{choice.model}"}))
    except LLMNotConfigured:
        await emitter.emit(ErrorEvent(code="llm_not_configured"))
    except Exception as exc:  # noqa: BLE001 - the person sees a generic error event
        logger.warning("turn.failed", extra={"extra_fields": exception_fields(exc)})
        await emitter.emit(ErrorEvent(code="turn_failed"))
    finally:
        await connectors.aclose()


async def resume(
    state: Any, *, user_id: uuid.UUID, thread_id: str, turn_id: str, approval_id: str, approve: bool
) -> None:
    emitter = Emitter(state.event_log, stream_key(thread_id, turn_id))
    await emitter.emit(TurnStarted(turn_id=turn_id))
    connectors = build_connectors()
    try:
        approval = await approvals.take(state.redis, user_id=user_id, approval_id=approval_id)
        if approval is None:
            await emitter.emit(ErrorEvent(code="approval_not_found"))
            return
        kind, payload = approval["kind"], approval["payload"]
        async with async_session_factory() as db:
            note = await _carry_out(db, state, emitter, connectors, user_id, kind, payload, approve)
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
) -> str:
    if kind == "remember_fact":
        fact = await memory_repository.decide(
            db, user_id=user_id, fact_id=uuid.UUID(payload["fact_id"]), confirm=approve
        )
        if fact is None:
            return "That fact was already decided."
        return f"Remembered: {fact.key}." if approve else "Okay, I won't remember that."
    if not approve:
        return "Okay, I left that as it was."
    if kind == "create_goal":
        intent: dict[str, Any] = {}
        if payload.get("details") and payload["journey"] == "founder":
            intent = {"customer_types": [payload["details"]]}
        goal = await connectors.api.create_goal(
            user_id, journey=payload["journey"], title=payload["title"], intent=intent
        )
        return f'Added the goal "{goal["title"]}".'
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
        )
        await emitter.emit(
            WorkflowStarted(
                plan_id=str(plan_id),
                goal_id=payload["goal_id"],
                summary="Searching, checking fit and saving matches",
            )
        )
        return "Started. Results will appear in your companies and in Today."
    return "Nothing to do."
