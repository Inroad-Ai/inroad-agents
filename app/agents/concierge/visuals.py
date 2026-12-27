"""Ask's tables, charts and diagrams. The model sends typed data and code decides whether it
holds together; the web draws it. Nothing here is markup, so nothing in it can run."""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from app.agents.concierge.files import worked_out
from app.agents.concierge.sheets import Request, SheetProblem, numbers_of, read_numbers, written_in
from app.streaming.events import BlockEvent

if TYPE_CHECKING:
    from app.agents.concierge.tools import TurnDeps

MAX_COLUMNS, MAX_ROWS = 8, 50
MAX_POINTS, MAX_SLICES, MAX_SERIES = 30, 8, 4
MAX_BOXES = 30
_CELL_CHARS = 300
_URL = re.compile(r"https?://[^\s<>\"')\]]+")

Cell = str | int | float | None


class SheetPick(BaseModel):
    """Take the figures from an attached sheet, worked out as work_out does."""

    file: str = Field(description="The file's id, such as f1.")
    request: Request
    sheet: str = Field(default="", description="Only when the file has several sheets.")


class Series(BaseModel):
    name: str = Field(max_length=80)
    values: list[float | None] = Field(description="One for each label; null when not known.")


class Box(BaseModel):
    id: str = Field(max_length=40, description="A short id of your own, used by the arrows.")
    label: str = Field(min_length=1, max_length=120)
    when: str = Field(default="", max_length=40, description="For a timeline: its date or time.")


class Arrow(BaseModel):
    start: str = Field(description="The id of the box it leaves.")
    end: str = Field(description="The id of the box it points to.")
    label: str = Field(default="", max_length=60)


class NotDrawn(ValueError):
    """Why it was not drawn; the message says what to change."""


def _whole(value: float | None) -> int | float | None:
    return int(value) if value is not None and value == int(value) else value


def _known_links(d: TurnDeps, *texts: Any) -> None:
    read = "\n".join([*d.seen, d.said])
    for text in texts:
        for url in _URL.findall(str(text)):
            if url.rstrip(".,;") not in read:
                raise NotDrawn(f"You have not read {url}. Name only addresses you read.")


def _checked(d: TurnDeps, values: list[Any]) -> bool:
    """Whether every figure is one this chat read or was told, by value."""
    about = json.dumps([d.pack.profile, d.pack.goals, d.pack.facts], default=str)
    read = numbers_of("\n".join([*d.seen, d.said, about]))
    return all(
        abs(value) in read if isinstance(value, int | float) else written_in(str(value), read)
        for value in values
        if value is not None
    )


def _named(source: str) -> str:
    if not source.strip():
        raise NotDrawn("Say in source where this comes from: a page's address, a file, our data.")
    return source.strip()


def _from_the_sheet(d: TurnDeps, source: str, asked: set[str]) -> None:
    """Figures of an attached sheet come from the sheet, not from the model's typing. Said
    once: what one request cannot express, such as two sheets together, goes through."""
    name = next(
        (f["name"] for f in d.files if f["kind"] == "sheet" and _same(f["name"], source)), None
    )
    if name and name not in asked:
        asked.add(name)
        raise NotDrawn(
            f"Take the figures from {name} with `sheet`, giving the request you gave work_out, "
            "instead of typing them. Only if one request cannot give them, call again as it was."
        )


def _same(name: str, source: str) -> bool:
    return name.casefold() in source.casefold()


def _slices(values: list[float | None]) -> None:
    if any(v is None or v < 0 for v in values) or not any(values):
        raise NotDrawn("A pie needs parts of one whole, none of them empty or negative. Use bar.")


def _tree(boxes: list[Box], arrows: list[Arrow]) -> None:
    parents = {a.end: a.start for a in arrows}
    roots = [b.id for b in boxes if b.id not in parents]
    reached = set(roots)
    for _ in boxes:
        reached |= {end for end, start in parents.items() if start in reached}
    if len(roots) != 1 or len(arrows) != len(boxes) - 1 or len(reached) != len(boxes):
        raise NotDrawn(
            "A mind map has one middle box, and every other box has one arrow into it, from the "
            "box it belongs to. Use the flow layout for anything else."
        )


def visual_tools(d: TurnDeps, saw: Callable[[str], None]) -> list[Callable[..., Awaitable[str]]]:
    asked_for_sheet: set[str] = set()

    async def show(name: str, label: str, block: dict[str, Any], figures: Any = None) -> str:
        async with d.emitter.tool(name, label, block["title"]) as step:
            step.done("Drawn")
        await d.emitter.emit(BlockEvent(block=block))
        said = "Shown below your answer. Say in a sentence or two what it shows; don't repeat it."
        if not block.get("checked", True):
            said += (
                " Some of its figures are in nothing you read, so it is marked as not checked. "
                "Say where they come from."
            )
        if block.get("note"):
            said += f" Tell them: {block['note']}"
        if figures is not None:
            said += f" Its figures: {json.dumps(figures, ensure_ascii=False, default=str)}"
            saw(said)
        return said

    async def show_table(
        title: str,
        columns: list[str] | None = None,
        rows: list[list[Cell]] | None = None,
        source: str = "",
        sheet: SheetPick | None = None,
    ) -> str:
        """Show a table: several things compared on the same points, or rows of a sheet. Up
        to 8 columns and 50 rows, short cells. Give either `sheet`, for figures from an
        attached file, or columns, rows and the source they come from."""
        note, checked = "", True
        try:
            if sheet:
                _, source, result = await worked_out(d, sheet.file, sheet.sheet, sheet.request)
                columns, rows, note = result.columns, result.rows, result.note
            elif not columns or not rows:
                raise NotDrawn("A table needs columns and rows, or a sheet to take them from.")
            else:
                source = _named(source)
                _from_the_sheet(d, source, asked_for_sheet)
                if len(columns) > MAX_COLUMNS or len(rows) > MAX_ROWS:
                    raise NotDrawn(f"At most {MAX_COLUMNS} columns and {MAX_ROWS} rows.")
                if any(len(row) != len(columns) for row in rows):
                    raise NotDrawn(f"Every row needs {len(columns)} cells, one for each column.")
                cells = [c for row in rows for c in row]
                _known_links(d, title, source, *cells)
                checked = _checked(d, cells)
        except (NotDrawn, SheetProblem) as problem:
            return f"Not shown. {problem}"
        block = {
            "kind": "table",
            "title": title[:120],
            "columns": [c[:120] for c in columns],
            "rows": [[c[:_CELL_CHARS] if isinstance(c, str) else c for c in r] for r in rows],
            "source": source[:300],
            "note": note,
            "checked": checked,
        }
        return await show("show_table", "Making a table", block, block["rows"] if sheet else None)

    async def show_chart(
        chart: Literal["bar", "line", "pie"],
        title: str,
        labels: list[str] | None = None,
        series: list[Series] | None = None,
        unit: str = "",
        source: str = "",
        sheet: SheetPick | None = None,
    ) -> str:
        """Draw a chart: bar compares amounts, line shows change over time, pie shows parts
        of one whole. Up to 30 labels (8 in a pie) and 4 series. Give either `sheet`, for
        figures from an attached file (the first column becomes the labels), or labels,
        series and the source they come from. unit is what the figures count, such as $."""
        note, checked = "", True
        try:
            if sheet:
                _, source, result = await worked_out(d, sheet.file, sheet.sheet, sheet.request)
                labels = [str("" if row[0] is None else row[0]) for row in result.rows]
                series = []
                for at, heading in enumerate(result.columns[1:], start=1):
                    values = read_numbers([row[at] for row in result.rows])[0]
                    if not any(v is not None for v in values):
                        raise NotDrawn(f"{heading} has no numbers to draw. Leave it out.")
                    series.append(Series(name=heading[:80], values=values))
                note = result.note
            if not labels or not series:
                raise NotDrawn("A chart needs labels and series, or a sheet to take them from.")
            most = MAX_SLICES if chart == "pie" else MAX_POINTS
            if len(labels) > most:
                raise NotDrawn(
                    f"At most {most} labels here. Keep the largest with top={most - 1}, or "
                    "group dates by month or year."
                )
            if len(series) > (1 if chart == "pie" else MAX_SERIES):
                raise NotDrawn(f"At most {MAX_SERIES} series, and one in a pie.")
            if any(len(s.values) != len(labels) for s in series):
                raise NotDrawn(f"Every series needs {len(labels)} values, one for each label.")
            figures = [v for s in series for v in s.values]
            if not any(v is not None for v in figures):
                raise NotDrawn("There are no figures in it.")
            if chart == "pie":
                _slices(figures)
            if not sheet:
                source = _named(source)
                _from_the_sheet(d, source, asked_for_sheet)
                _known_links(d, title, source, *labels)
                checked = _checked(d, figures)
        except (NotDrawn, SheetProblem) as problem:
            return f"Not shown. {problem}"
        block = {
            "kind": "chart",
            "chart": chart,
            "title": title[:120],
            "labels": [label[:80] for label in labels],
            "series": [{"name": s.name, "values": [_whole(v) for v in s.values]} for s in series],
            "unit": unit[:20],
            "source": source[:300],
            "note": note,
            "checked": checked,
        }
        shown = {"labels": block["labels"], "series": block["series"]}
        return await show("show_chart", "Drawing a chart", block, shown if sheet else None)

    async def show_diagram(
        title: str,
        layout: Literal["flow", "timeline", "mindmap"],
        boxes: list[Box],
        source: str,
        arrows: list[Arrow] | None = None,
    ) -> str:
        """Draw a diagram of up to 30 boxes with short labels. flow: steps, or who reports to
        whom, joined by arrows. timeline: events in order, each with `when`, no arrows.
        mindmap: one middle idea with branches, an arrow from each box to its own parts.
        source is where it comes from, or "General knowledge"."""
        joined = [] if layout == "timeline" else arrows or []
        try:
            source = _named(source)
            ids = [b.id for b in boxes]
            if not 2 <= len(boxes) <= MAX_BOXES:
                raise NotDrawn(f"A diagram has 2 to {MAX_BOXES} boxes.")
            if twice := next((i for i in ids if ids.count(i) > 1), None):
                raise NotDrawn(f"Two boxes have the id {twice!r}. Give each its own.")
            for end in (e for a in joined for e in (a.start, a.end)):
                if end not in ids:
                    raise NotDrawn(f"An arrow uses {end!r}, which is not the id of a box.")
            if layout == "timeline" and not all(b.when.strip() for b in boxes):
                raise NotDrawn("Every box in a timeline needs its date or time in when.")
            if layout == "flow" and not joined:
                raise NotDrawn("A flow needs arrows between its boxes.")
            if layout == "mindmap":
                _tree(boxes, joined)
            _known_links(d, title, source, *(b.label for b in boxes))
        except NotDrawn as problem:
            return f"Not shown. {problem}"
        block = {
            "kind": "diagram",
            "layout": layout,
            "title": title[:120],
            "boxes": [b.model_dump() for b in boxes],
            "arrows": [a.model_dump() for a in joined],
            "source": source[:300],
        }
        return await show("show_diagram", "Drawing a diagram", block)

    return [show_table, show_chart, show_diagram]
