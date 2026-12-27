"""Tables, charts and diagrams in Ask: the model describes them, code checks them, and a
figure nobody read is marked as not checked."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from app.agents.concierge.tools import TurnDeps, build_tools
from app.context.builder import ContextPack
from app.conversations import service
from app.conversations.models import Conversation
from app.streaming.emitter import Emitter
from tests.runtime.fakes import FakeApi, FakeSourcing

SHEET = {
    "id": str(uuid.uuid4()),
    "name": "sales.csv",
    "kind": "sheet",
    "text": "",
    "sheets": [
        {
            "name": "Sales",
            "columns": ["Month", "Region", "Amount"],
            "rows": [["Jan 2026", "North", 1200], ["Feb 2026", "South", 800]],
        }
    ],
    "note": "",
}


class _Ask:
    def __init__(self, tools: dict[str, Any], log: Any, deps: TurnDeps) -> None:
        self.tools, self.log, self.deps = tools, log, deps

    async def __call__(self, name: str, **args: Any) -> str:
        return str(await self.tools[name].ainvoke(args))

    async def blocks(self) -> list[dict[str, Any]]:
        events = await self.log.read_after("turn:visuals", 0)
        return [e.block for e in events if e.type == "block"]


@pytest.fixture
async def ask(db_session, redis, log) -> _Ask:
    user = uuid.uuid4()
    db_session.add(Conversation(user_id=user, thread_id="thread-visuals", title="x"))
    await db_session.flush()
    files = await service._keep_files(db_session, user, "thread-visuals", [SHEET])
    tools = type("T", (), {"sourcing": FakeSourcing(), "api": FakeApi(uuid.uuid4())})()
    deps = TurnDeps(
        user_id=user,
        db=db_session,
        redis=redis,
        tools=tools,  # type: ignore[arg-type]
        pack=ContextPack(user_id=user, profile={}, goals=[], saved_domains=frozenset()),
        emitter=Emitter(log, "turn:visuals"),
        thread_id="thread-visuals",
        files=files or [],
        seen=["Acme raised $1,200 in 2025. Read at https://news.example/acme"],
    )
    return _Ask({t.name: t for t in build_tools(deps)}, log, deps)


FROM_SHEET = {"file": "f1", "request": {"group_by": "Month", "by": "month", "values": ["Amount"]}}


async def test_a_chart_of_a_sheet_is_worked_out_again_from_the_file(ask):
    said = await ask("show_chart", chart="line", title="Sales by month", sheet=FROM_SHEET)
    assert "below" in said
    (block,) = await ask.blocks()
    assert block == {
        "kind": "chart",
        "chart": "line",
        "title": "Sales by month",
        "labels": ["Jan 2026", "Feb 2026"],
        "series": [{"name": "Sum of Amount", "values": [1200, 800]}],
        "unit": "",
        "source": "sales.csv",
        "note": "",
        "checked": True,
    }


async def test_a_table_of_a_sheet_shows_its_rows(ask):
    request = {"how": "rows", "columns": ["Region", "Amount"]}
    await ask("show_table", title="Sales", sheet={"file": "f1", "request": request})
    (block,) = await ask.blocks()
    assert block["columns"] == ["Region", "Amount"]
    assert block["rows"] == [["North", 1200], ["South", 800]]
    assert (block["source"], block["checked"]) == ("sales.csv", True)


@pytest.mark.parametrize(("value", "checked"), [(1200, True), (1300, False)])
async def test_figures_from_elsewhere_are_looked_for_in_what_was_read(ask, value, checked):
    said = await ask(
        "show_chart",
        chart="bar",
        title="Raised",
        labels=["Acme", "Fintechzz"],
        series=[{"name": "Raised", "values": [value, None]}],
        source="https://news.example/acme",
    )
    (block,) = await ask.blocks()
    assert block["checked"] is checked
    assert ("not checked" in said) is not checked
    # Said back, the figure would count as read the next time.
    assert "1300" not in said


async def test_a_table_with_a_figure_nobody_read_is_marked(ask):
    table = {"title": "Offers", "columns": ["Company", "Pay"], "source": "What you told me"}
    await ask("show_table", rows=[["Acme", "$1,200"]], **table)
    await ask("show_table", rows=[["Acme", "$9,999"]], **table)
    assert [b["checked"] for b in await ask.blocks()] == [True, False]


BAR = {"chart": "bar", "title": "T", "source": "Your chat"}
TABLE = {"title": "T", "source": "Your chat"}
ARROWS = {"title": "T", "source": "Your chat", "layout": "flow"}
BOXES = [{"id": "a", "label": "Apply"}, {"id": "b", "label": "Interview"}]


@pytest.mark.parametrize(
    ("name", "args", "says"),
    [
        ("show_chart", {**BAR, "labels": ["A"], "series": [{"name": "x", "values": [1, 2]}]}, "1"),
        ("show_chart", {**BAR, "labels": [], "series": []}, "labels"),
        ("show_chart", {**BAR, "labels": ["A"], "series": [{"name": "x", "values": [None]}]}, "no"),
        (
            "show_chart",
            {
                **BAR,
                "chart": "pie",
                "labels": ["A", "B"],
                "series": [{"name": "x", "values": [1, -2]}],
            },
            "pie",
        ),
        ("show_table", {**TABLE, "columns": ["A", "B"], "rows": [["x"]]}, "2"),
        ("show_table", {**TABLE, "columns": ["A"], "rows": []}, "rows"),
        ("show_table", {"title": "T", "columns": ["A"], "rows": [["x"]]}, "source"),
        (
            "show_table",
            {**TABLE, "columns": ["A"], "rows": [["x"]], "source": "https://made.example/up"},
            "https://made.example/up",
        ),
        ("show_diagram", {**ARROWS, "boxes": BOXES, "arrows": [{"start": "a", "end": "z"}]}, "'z'"),
        ("show_diagram", {**ARROWS, "boxes": [BOXES[0], BOXES[0]], "arrows": []}, "'a'"),
        ("show_diagram", {**ARROWS, "boxes": BOXES, "arrows": []}, "arrows"),
        ("show_diagram", {**ARROWS, "layout": "timeline", "boxes": BOXES}, "when"),
        (
            "show_diagram",
            {
                **ARROWS,
                "layout": "mindmap",
                "boxes": BOXES,
                "arrows": [{"start": "a", "end": "b"}, {"start": "b", "end": "a"}],
            },
            "one middle",
        ),
    ],
)
async def test_a_picture_that_does_not_hold_together_is_not_drawn(ask, name, args, says):
    assert says in await ask(name, **args)
    assert await ask.blocks() == []


async def test_a_diagram_is_sent_as_boxes_and_arrows(ask):
    arrows = [{"start": "a", "end": "b", "label": "2 weeks"}]
    said = await ask("show_diagram", **ARROWS, boxes=BOXES, arrows=arrows)
    assert "below" in said
    (block,) = await ask.blocks()
    assert block["boxes"][1] == {"id": "b", "label": "Interview", "when": ""}
    assert block["arrows"] == arrows
    assert (block["kind"], block["layout"]) == ("diagram", "flow")


async def test_the_graph_fills_what_was_read_from_the_chat_and_its_tools(ask, log):
    from langchain_core.messages import AIMessage
    from langgraph.checkpoint.memory import InMemorySaver

    from app.agents.concierge.graph import build_graph
    from tests.runtime.test_concierge import ScriptedModel

    ask.deps.seen.clear()
    chart = {
        "chart": "bar",
        "title": "Pay",
        "labels": ["A", "B"],
        "series": [{"name": "Pay", "values": [4100, 777]}],
        "source": "What you told me",
    }
    calls = [
        AIMessage("777 it is", tool_calls=[{"name": "show_chart", "args": chart, "id": "c1"}]),
        AIMessage("", tool_calls=[{"name": "show_chart", "args": chart, "id": "c2"}]),
        AIMessage("done"),
    ]
    graph = build_graph(
        ScriptedModel(script=calls),
        [ask.tools["show_chart"]],
        InMemorySaver(),
        Emitter(log, "turn:graph"),
        "system",
        seen=ask.deps.seen,
    )
    config = {"configurable": {"thread_id": "t"}, "recursion_limit": 12}
    await graph.ainvoke({"messages": [("user", "A pays 4100, B pays 770")]}, config)
    # 4100 was said by the person; 777 only by the model, twice.
    assert [b["checked"] for b in await ask.blocks()] == [False, False]
    assert "4100" in " ".join(ask.deps.seen) and "777" not in " ".join(ask.deps.seen)


async def test_figures_from_a_sheet_are_not_retyped_when_the_sheet_can_give_them(ask):
    typed = {
        "chart": "bar",
        "title": "Sales",
        "labels": ["North", "South"],
        "series": [{"name": "Sales", "values": [1200, 2025]}],
        "source": "Sales.csv",
    }
    assert "`sheet`" in await ask("show_chart", **typed)
    assert await ask.blocks() == []
    # Two sheets side by side is more than one request can say, so asking again is enough.
    await ask("show_chart", **typed)
    assert [b["kind"] for b in await ask.blocks()] == ["chart"]
