"""Sums over one attached sheet, done in code: a model's arithmetic is a guess.
Whatever could not be read is said in the result's note, never dropped quietly."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

# The most rows or groups one answer carries.
MAX_ROWS = 50
EMPTY = "(empty)"
NO_DATE = "(no date)"

How = Literal["sum", "average", "count", "min", "max", "rows"]
Test = Literal[
    "is", "is_not", "contains", "more_than", "at_least", "less_than", "at_most",
    "before", "after", "empty", "not_empty",
]  # fmt: skip


class Filter(BaseModel):
    column: str = Field(max_length=200)
    test: Test
    value: str = Field(default="", max_length=200, description="A date is YYYY-MM-DD.")


class Request(BaseModel):
    group_by: str = Field(default="", description="A column: one line per value in it.")
    by: Literal["value", "month", "year"] = Field(
        default="value", description="For a date column in group_by: one line per month or year."
    )
    how: How = Field(default="sum", description="rows lists plain rows; count counts rows.")
    values: list[str] = Field(
        default_factory=list, max_length=4, description="Number columns to work out."
    )
    where: list[Filter] = Field(
        default_factory=list, max_length=6, description="Only rows that pass all of these."
    )
    columns: list[str] = Field(
        default_factory=list, max_length=8, description="With how=rows: the columns to list."
    )
    sort_by: str = Field(default="", description="With how=rows: the column to sort by.")
    smallest_first: bool = False
    top: int | None = Field(
        default=None, ge=1, le=MAX_ROWS, description="Only the first so many, by size."
    )


class SheetProblem(ValueError):
    """The request does not fit the sheet; the message says what to change."""


@dataclass
class Result:
    columns: list[str]
    rows: list[list[Any]]
    # Rows that went into it, and how many groups there were before any cut.
    used: int
    groups: int
    note: str = ""


_CURRENCY = {
    "$": "USD", "€": "EUR", "£": "GBP", "¥": "JPY", "₹": "INR", "₨": "PKR", "RS": "PKR",
    "USD": "USD", "EUR": "EUR", "GBP": "GBP", "JPY": "JPY", "INR": "INR", "PKR": "PKR",
    "CAD": "CAD", "AUD": "AUD", "AED": "AED", "SAR": "SAR", "CHF": "CHF", "CNY": "CNY",
}  # fmt: skip
_MONEY = re.compile(r"[$€£¥₹₨]|\b(?:Rs|USD|EUR|GBP|JPY|INR|PKR|CAD|AUD|AED|SAR|CHF|CNY)\b\.?", re.I)
_COMMA_DECIMAL = re.compile(r"^-?\d{1,3}(?:\.\d{3})+,\d+$|^-?\d+,\d{1,2}$")
_POINT_DECIMAL = re.compile(r"^-?\d{1,3}(?:,\d{3})+\.\d+$|^-?\d+\.\d{1,2}$")
_PLAIN = re.compile(r"^-?(?:\d+|\d{1,3}(?:,\d{3})+)?(?:\.\d+)?$")


def _bare(cell: str) -> str:
    """The figure without its currency, percent sign, spaces or brackets."""
    text = _MONEY.sub("", cell).replace("\u2212", "-")
    text = re.sub(r"[\s\u00a0\u202f%']", "", text)
    if text.startswith("(") and text.endswith(")"):
        text = "-" + text[1:-1]
    return text


def read_numbers(cells: list[Any]) -> tuple[list[float | None], list[str]]:
    """Every cell of one column as a number, and what to say about the column. A column is
    read one way throughout: 1.000 is a thousand only where commas mark the decimals."""
    texts = [_bare(c) for c in cells if isinstance(c, str)]
    commas = any(_COMMA_DECIMAL.match(t) for t in texts)
    points = any(_POINT_DECIMAL.match(t) for t in texts)
    european = commas and not points

    def one(cell: Any) -> float | None:
        if isinstance(cell, bool) or cell is None:
            return None
        if isinstance(cell, int | float):
            return float(cell) if math.isfinite(cell) else None
        text = _bare(cell)
        if european:
            text = text.replace(".", "").replace(",", ".")
        if text in ("", "-", ".") or not _PLAIN.match(text):
            return None
        return float(text.replace(",", ""))

    notes = []
    if commas and points:
        notes.append("some figures mark decimals with a comma and some with a point")
    money = {
        _CURRENCY[found.group().upper().rstrip(".")]
        for c in cells
        if isinstance(c, str)
        for found in _MONEY.finditer(c)
    }
    if len(money) > 1:
        notes.append(f"more than one currency ({', '.join(sorted(money))}), added as they are")
    return [one(c) for c in cells], notes


_SLASHED = re.compile(r"^(\d{1,2})[/.-](\d{1,2})[/.-](\d{4}|\d{2})\b")
_WRITTEN = ("%d %b %Y", "%d %B %Y", "%b %d %Y", "%B %d %Y", "%d-%b-%Y", "%d-%b-%y")
_MONTHS_ONLY = ("%Y-%m", "%b %Y", "%B %Y", "%b-%y", "%b-%Y", "%m/%Y")


def _dates(cells: list[Any], *, loose: bool = False) -> tuple[list[date | None], str]:
    """Every cell of one column as a date, and a note when day and month could be either way
    round. `loose` also takes a month or a year on its own, for grouping."""
    slashed = [m for c in cells if isinstance(c, str) and (m := _SLASHED.match(c.strip()))]
    day_first = not any(int(m[2]) > 12 for m in slashed)
    sure = not day_first or any(int(m[1]) > 12 for m in slashed)

    def one(cell: Any) -> date | None:
        if isinstance(cell, bool) or cell is None:
            return None
        text = " ".join(str(cell).replace(",", " ").split())
        if match := _SLASHED.match(text):
            first, second, year = int(match[1]), int(match[2]), int(match[3])
            day, month = (first, second) if day_first else (second, first)
            try:
                return date(year if year > 99 else 2000 + year, month, day)
            except ValueError:
                return None
        if re.match(r"\d{4}-\d\d-\d\d", text):
            try:
                return datetime.fromisoformat(text).date()
            except ValueError:
                return None
        for form in _WRITTEN + (_MONTHS_ONLY if loose else ()):
            try:
                return datetime.strptime(text, form).date()  # noqa: DTZ007 - a day, not a moment
            except ValueError:
                continue
        if loose and re.fullmatch(r"(?:19|20)\d\d(?:\.0)?", text):
            return date(int(text[:4]), 1, 1)
        return None

    found = [one(cell) for cell in cells]
    return found, "" if sure or not slashed else "dates were read as day/month/year"


def _clean(value: float | None) -> int | float | None:
    if value is None:
        return None
    value = round(value, 6)
    return int(value) if value == int(value) else value


def _is_empty(cell: Any) -> bool:
    return cell is None or (isinstance(cell, str) and not cell.strip())


def _fold(cell: Any) -> str:
    return " ".join(str(cell).split()).casefold()


@dataclass
class _Sheet:
    columns: list[str]
    rows: list[list[Any]]
    notes: list[str] = field(default_factory=list)

    def index(self, name: str) -> int:
        folded = [_fold(c) for c in self.columns]
        if name in self.columns:
            return self.columns.index(name)
        if _fold(name) in folded:
            return folded.index(_fold(name))
        raise SheetProblem(
            f"There is no column {name!r}. The columns are: {', '.join(self.columns)}."
        )

    def cells(self, at: int) -> list[Any]:
        return [row[at] if at < len(row) else None for row in self.rows]

    def say(self, note: str) -> None:
        if note and note not in self.notes:
            self.notes.append(note)

    def numbers(self, at: int) -> list[float | None]:
        cells = self.cells(at)
        found, notes = read_numbers(cells)
        name = self.columns[at]
        if not any(n is not None for n in found):
            raise SheetProblem(f"{name} has no numbers in it. Pick another column.")
        missed = sum(n is None and not _is_empty(c) for n, c in zip(found, cells, strict=True))
        if missed:
            one = missed == 1
            self.say(
                f"{missed} value{'' if one else 's'} in {name} {'is' if one else 'are'} not "
                f"{'a number' if one else 'numbers'} and {'was' if one else 'were'} left out"
            )
        for note in notes:
            self.say(f"{name}: {note}")
        return found

    def dates(self, at: int, *, loose: bool = False) -> list[date | None]:
        found, note = _dates(self.cells(at), loose=loose)
        if not any(found):
            raise SheetProblem(f"{self.columns[at]} has no dates in it. Pick another column.")
        self.say(f"{self.columns[at]}: {note}" if note else "")
        return found


_COMPARE: dict[str, Callable[[Any, Any], bool]] = {
    "more_than": lambda a, b: a > b,
    "at_least": lambda a, b: a >= b,
    "less_than": lambda a, b: a < b,
    "at_most": lambda a, b: a <= b,
    "after": lambda a, b: a > b,
    "before": lambda a, b: a < b,
}


def _passes(sheet: _Sheet, rule: Filter) -> list[bool]:
    at = sheet.index(rule.column)
    cells = sheet.cells(at)
    if rule.test in ("empty", "not_empty"):
        return [_is_empty(c) == (rule.test == "empty") for c in cells]
    if rule.test in ("is", "is_not", "contains"):
        wanted = _fold(rule.value)
        if rule.test == "contains":
            return [not _is_empty(c) and wanted in _fold(c) for c in cells]
        number = read_numbers([rule.value])[0][0]
        figures = read_numbers(cells)[0] if number is not None else [None] * len(cells)
        same = [
            (not _is_empty(c) and _fold(c) == wanted) or (n is not None and n == number)
            for c, n in zip(cells, figures, strict=True)
        ]
        return same if rule.test == "is" else [not s for s in same]
    limit: Any
    found: list[Any]
    if rule.test in ("before", "after"):
        limit, found = _dates([rule.value])[0][0], list(sheet.dates(at))
        if limit is None:
            raise SheetProblem(f"{rule.value!r} is not a date. Write it as YYYY-MM-DD.")
    else:
        limit, found = read_numbers([rule.value])[0][0], list(sheet.numbers(at))
        if limit is None:
            raise SheetProblem(f"{rule.value!r} is not a number.")
    compare = _COMPARE[rule.test]
    return [v is not None and compare(v, limit) for v in found]


def _figure(how: How, numbers: list[float]) -> int | float | None:
    if not numbers:
        return None
    if how == "average":
        return _clean(math.fsum(numbers) / len(numbers))
    if how in ("min", "max"):
        return _clean(min(numbers) if how == "min" else max(numbers))
    return _clean(math.fsum(numbers))


def _list_rows(sheet: _Sheet, request: Request) -> Result:
    names = request.columns or sheet.columns[:8]
    shown = [sheet.index(name) for name in names]
    if not request.columns and len(sheet.columns) > 8:
        sheet.say(f"only the first 8 of {len(sheet.columns)} columns are listed")
    order = list(range(len(sheet.rows)))
    if request.sort_by:
        at = sheet.index(request.sort_by)
        keys = _sort_keys(sheet.cells(at))
        filled = [i for i in order if keys[i] is not None]
        # A cell with nothing to sort by goes last either way round.
        order = sorted(filled, key=lambda i: keys[i], reverse=not request.smallest_first)
        order += [i for i in range(len(sheet.rows)) if keys[i] is None]
    limit = request.top or MAX_ROWS
    if len(order) > limit:
        sheet.say(f"{len(order) - limit} more rows are not listed")
    cells = [sheet.cells(at) for at in shown]
    return Result(
        columns=[sheet.columns[at] for at in shown],
        rows=[[column[i] for column in cells] for i in order[:limit]],
        used=len(order),
        groups=len(order),
    )


def _sort_keys(cells: list[Any]) -> list[Any]:
    """Numbers sort as numbers and dates as dates where most of the column is one."""
    filled = sum(not _is_empty(c) for c in cells)
    for found in (read_numbers(cells)[0], _dates(cells)[0]):
        if sum(v is not None for v in found) * 2 > filled:
            return list(found)
    return [None if _is_empty(c) else _fold(c) for c in cells]


def _group_keys(sheet: _Sheet, request: Request) -> tuple[list[Any], dict[Any, str], bool]:
    """Each row's group, each group's label, and whether the groups have an order of their own
    (time, or numbers)."""
    at = sheet.index(request.group_by)
    cells = sheet.cells(at)
    if request.by != "value":
        days = sheet.dates(at, loose=True)
        first = [d and date(d.year, d.month if request.by == "month" else 1, 1) for d in days]
        form = "%b %Y" if request.by == "month" else "%Y"
        labels: dict[Any, str] = {d: d.strftime(form) for d in first if d}
        if missing := sum(d is None for d in first):
            labels[None] = NO_DATE
            sheet.say(
                f"{missing} row{'s' if missing > 1 else ''} without a date in {sheet.columns[at]}"
            )
        return list(first), labels, True
    filled = [c for c in cells if not _is_empty(c)]
    dated = _dates(cells)[0]
    if filled and sum(d is not None for d in dated) == len(filled):
        days = sheet.dates(at)
        labels = {d: d.isoformat() if d else EMPTY for d in days}
        return list(days), labels, True
    if filled and all(isinstance(c, int | float) and not isinstance(c, bool) for c in filled):
        labels = {c: EMPTY if c is None else str(_clean(c)) for c in cells}
        return list(cells), labels, True
    keys = [None if _is_empty(c) else _fold(c) for c in cells]
    labels = {}
    for key, cell in zip(keys, cells, strict=True):
        labels.setdefault(key, EMPTY if key is None else " ".join(str(cell).split()))
    return keys, labels, False


def _headings(sheet: _Sheet, request: Request, at: list[int]) -> list[str]:
    if request.how == "count":
        return ["Rows"]
    word = {"sum": "Sum", "average": "Average", "min": "Smallest", "max": "Largest"}[request.how]
    return [f"{word} of {sheet.columns[i]}" for i in at]


def work_out(sheet: dict[str, Any], request: Request) -> Result:
    whole = _Sheet(list(sheet["columns"]), list(sheet["rows"]))
    keep = [True] * len(whole.rows)
    for rule in request.where:
        keep = [a and b for a, b in zip(keep, _passes(whole, rule), strict=True)]
    left = _Sheet(
        whole.columns, [r for r, k in zip(whole.rows, keep, strict=True) if k], whole.notes
    )
    if not left.rows:
        raise SheetProblem("No row matches that. Check the values in the column first.")
    result = _list_rows(left, request) if request.how == "rows" else _grouped(left, request)
    result.note = ". ".join(n[0].upper() + n[1:] for n in left.notes if n)
    return result


def _grouped(sheet: _Sheet, request: Request) -> Result:
    at = [sheet.index(name) for name in request.values] if request.how != "count" else []
    if request.how != "count" and not at:
        raise SheetProblem(
            f"Say which columns in values to work out. The columns are: {', '.join(sheet.columns)}."
        )
    figures = [sheet.numbers(i) for i in at]
    keys: list[Any] = ["all"] * len(sheet.rows)
    labels: dict[Any, str] = {"all": "All rows"}
    natural = False
    if request.group_by:
        keys, labels, natural = _group_keys(sheet, request)
    members: dict[Any, list[int]] = {}
    for row, key in enumerate(keys):
        members.setdefault(key, []).append(row)

    def line(label: str, rows: list[int]) -> list[Any]:
        if request.how == "count":
            return [label, len(rows)]
        found = [[n for i in rows if (n := column[i]) is not None] for column in figures]
        return [label, *(_figure(request.how, numbers) for numbers in found)]

    lines = {key: line(labels[key], rows) for key, rows in members.items()}
    total = len(lines)
    if natural and request.top is None:
        order = sorted(k for k in lines if k is not None)
        order += [k for k in lines if k is None]
        if total > MAX_ROWS:
            sheet.say(f"{total - MAX_ROWS} earlier groups are not listed")
            order = order[-MAX_ROWS:]
        rows = [lines[k] for k in order]
    else:
        known = [k for k in lines if lines[k][1] is not None]
        order = sorted(known, key=lambda k: lines[k][1], reverse=not request.smallest_first)
        order += [k for k in lines if lines[k][1] is None]
        limit = request.top or MAX_ROWS
        rows = [lines[k] for k in order[:limit]]
        if rest := order[limit:]:
            if request.how in ("sum", "count"):
                others = [i for k in rest for i in members[k]]
                rows.append(line(f"Other ({len(rest)})", others))
            else:
                sheet.say(f"{len(rest)} more groups are not listed")
    used = (
        len(sheet.rows)
        if request.how == "count"
        else sum(any(column[i] is not None for column in figures) for i in range(len(sheet.rows)))
    )
    first = sheet.columns[sheet.index(request.group_by)] if request.group_by else ""
    return Result([first, *_headings(sheet, request, at)], rows, used, total)


_SEEN = re.compile(
    r"(?<![\w.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?!\d)"
    r"(?:\s?(k|m|bn|b|million|billion)(?![a-z]))?",
    re.IGNORECASE,
)
_SCALE = {"k": 1e3, "m": 1e6, "million": 1e6, "b": 1e9, "bn": 1e9, "billion": 1e9}


def _figures(text: str) -> list[set[float]]:
    """Each figure written in a text, by value: 1,200 and $1200.00 are the same. A shortened
    one has two values, since 3.4m may be written as 3.4 or 3400000."""
    found = []
    for match in _SEEN.finditer(text):
        value = float(match[1].replace(",", ""))
        scaled = round(value * _SCALE[match[2].lower()], 6) if match[2] else value
        found.append({value, scaled})
    return found


def numbers_of(text: str) -> set[float]:
    return set().union(*_figures(text))


def written_in(text: str, read: set[float]) -> bool:
    """Whether every figure in a text is among those read."""
    return all(values & read for values in _figures(text))
