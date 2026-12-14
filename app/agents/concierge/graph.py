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

from app.llm.output import text_of
from app.streaming.emitter import Emitter
from app.streaming.events import MessageDelta

HISTORY = 40
MAX_STEPS = 16  # LangGraph recursion limit: about 7 tool rounds per turn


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


def build_graph(
    model: BaseChatModel, tools: list[BaseTool], checkpointer: Any, emitter: Emitter, system: str
) -> Any:
    tool_map = {t.name: t for t in tools}
    bound = model.bind_tools(tools)

    async def agent(state: MessagesState) -> dict[str, Any]:
        full: Any = None
        async for chunk in bound.astream([SystemMessage(system), *recent(state["messages"])]):
            full = chunk if full is None else full + chunk
            text = text_of(chunk)
            if text:
                await emitter.emit(MessageDelta(text=text))
        return {"messages": [message_chunk_to_message(full) if full else AIMessage("")]}

    async def run_tools(state: MessagesState) -> dict[str, Any]:
        last = state["messages"][-1]
        results = []
        for call in getattr(last, "tool_calls", []):
            tool = tool_map.get(call["name"])
            try:
                content = await tool.ainvoke(call["args"]) if tool else "Unknown tool."
            except Exception:  # noqa: BLE001 - the model is told, the turn goes on
                content = "That tool failed. Tell the person briefly and carry on."
            results.append(ToolMessage(content=str(content), tool_call_id=call["id"]))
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
