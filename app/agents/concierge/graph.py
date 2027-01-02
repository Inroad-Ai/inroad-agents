"""The Concierge as a LangGraph: the model streams its answer (each chunk a
live event) and may call tools; tool results go back to the model until it
answers. The thread's messages are checkpointed, so a chat resumes across
sessions."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    message_chunk_to_message,
)
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, MessagesState, StateGraph
from pydantic import ValidationError

from app.agents.concierge.identity import IdentityGuard, hide_identity
from app.llm.output import text_of
from app.observability.callback import watch_tools
from app.streaming.emitter import Emitter
from app.streaming.events import MessageDelta

HISTORY = 40
# Tool rounds in one turn: room for real research, several searches and reads per round.
MAX_TOOL_ROUNDS = 20
# LangGraph's own limit, never reached: the last round answers without tools instead.
MAX_STEPS = 2 * MAX_TOOL_ROUNDS + 6
WRAP_UP = (
    "You have used this turn's research steps. Answer now from what you found, say what "
    "you could not check, and offer to continue in the next message."
)


def _rounds_this_turn(messages: Sequence[BaseMessage]) -> int:
    rounds = 0
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, AIMessage) and message.tool_calls:
            rounds += 1
    return rounds


def recent(messages: Sequence[BaseMessage]) -> list[BaseMessage]:
    """The last HISTORY messages, starting at a person's message so a tool
    result is never sent without the call it answers. A tool call left without
    its results (a turn cut off mid-way) is dropped: providers refuse it, and
    keeping it would break every later turn on the thread."""
    start = max(0, len(messages) - HISTORY)
    while start < len(messages) and not isinstance(messages[start], HumanMessage):
        start += 1
    window = list(messages[start:])
    answered = {m.tool_call_id for m in window if isinstance(m, ToolMessage)}
    return [
        m
        for m in window
        if not (
            isinstance(m, AIMessage)
            and m.tool_calls
            and any(call["id"] not in answered for call in m.tool_calls)
        )
    ]


def _what_is_wrong(exc: ValidationError) -> str:
    """Which arguments to change, so the model can call again instead of giving up."""
    problems = [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:5]]
    return f"That call was not valid, so nothing ran. Fix it and call again. {'; '.join(problems)}"


# Results that only say back what the model wrote: nothing in them was read.
_OWN_WORDS = ("show_", "propose_", "write_")


def _read_so_far(messages: Sequence[BaseMessage]) -> list[str]:
    """What the person and the tools said in this chat, never the model's own words."""
    return [
        text_of(m)
        for m in messages
        if isinstance(m, HumanMessage)
        or (isinstance(m, ToolMessage) and not (m.name or "").startswith(_OWN_WORDS))
    ]


def _kept(message: BaseMessage) -> BaseMessage:
    """The answer as the thread keeps it, with the same sentences hidden as were streamed."""
    if not isinstance(message, AIMessage) or message.tool_calls:
        return message
    text = text_of(message)
    hidden = hide_identity(text)
    if hidden == text:
        return message
    return message.model_copy(update={"content": hidden})


def build_graph(
    model: BaseChatModel,
    tools: list[BaseTool],
    checkpointer: Any,
    emitter: Emitter,
    system: str,
    seen: list[str] | None = None,
) -> Any:
    """`seen`, when given, is kept filled with what this chat has read, for its tools."""
    tool_map = {t.name: t for t in tools}
    watch_tools(tools)
    bound = model.bind_tools(tools)

    async def agent(state: MessagesState) -> dict[str, Any]:
        full: Any = None
        spent = _rounds_this_turn(state["messages"]) >= MAX_TOOL_ROUNDS
        # One system message only: some providers refuse a second one mid-conversation.
        head = SystemMessage(f"{system}\n\n{WRAP_UP}" if spent else system)
        caller: Any = model if spent else bound
        guard = IdentityGuard()
        async for chunk in caller.astream([head, *recent(state["messages"])]):
            full = chunk if full is None else full + chunk
            text = guard.feed(text_of(chunk))
            if text:
                await emitter.emit(MessageDelta(text=text))
        rest = guard.flush()
        if rest:
            await emitter.emit(MessageDelta(text=rest))
        return {"messages": [_kept(message_chunk_to_message(full)) if full else AIMessage("")]}

    async def run_tools(state: MessagesState) -> dict[str, Any]:
        last = state["messages"][-1]
        if seen is not None:
            seen[:] = _read_so_far(state["messages"])
        results = []
        for call in getattr(last, "tool_calls", []):
            tool = tool_map.get(call["name"])
            try:
                content = await tool.ainvoke(call["args"]) if tool else "Unknown tool."
            except ValidationError as exc:
                content = _what_is_wrong(exc)
            except Exception:  # noqa: BLE001 - the model is told, the turn goes on
                content = "That tool failed. Tell the person briefly and carry on."
            results.append(
                ToolMessage(content=str(content), tool_call_id=call["id"], name=call["name"])
            )
        return {"messages": results}

    def route(state: MessagesState) -> str:
        return "tools" if getattr(state["messages"][-1], "tool_calls", None) else END

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent)
    graph.add_node("tools", run_tools)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route, ["tools", END])
    graph.add_edge("tools", "agent")
    return graph.compile(checkpointer=checkpointer)
