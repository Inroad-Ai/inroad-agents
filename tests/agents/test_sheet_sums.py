"""Sums over an attached sheet, worked out in code. Every expected figure here was added up
by hand."""

from __future__ import annotations

import pytest

from app.agents.concierge.sheets import Filter, Request, SheetProblem, numbers_of, work_out

SALES = {
    "name": "Sales",
    "columns": ["Date", "Region", "Amount", "Units"],
    "rows": [
        ["2026-01-05", "North", "1,200", 3],
        ["2026-01-20", "South", "$300.50", 1],
        ["2026-02-02", "north ", 500, 2],
        ["2026-02-10", None, "n/a", 4],
        ["2025-12-31", "East", "(100)", 1],
    ],
}


def _ask(sheet=SALES, **request):
    return work_out(sheet, Request(**request))


def test_a_sum_per_group_reads_money_and_says_what_it_could_not_read():
    found = _ask(group_by="region", values=["amount"], how="sum")
    assert found.columns == ["Region", "Sum of Amount"]
    assert found.rows == [["North", 1700], ["South", 300.5], ["East", -100], ["(empty)", None]]
    assert found.used == 4
    assert "1 value in Amount is not a number" in found.note


def test_months_come_in_order_and_other_groups_largest_first():
    months = _ask(group_by="Date", by="month", values=["Units"], how="sum")
    assert months.rows == [["Dec 2025", 1], ["Jan 2026", 4], ["Feb 2026", 6]]
    years = _ask(group_by="Date", by="year", how="count")
    assert years.rows == [["2025", 1], ["2026", 4]]
    regions = _ask(group_by="Region", values=["Units"], how="sum")
    assert [r[1] for r in regions.rows] == [5, 4, 1, 1]


@pytest.mark.parametrize(
    ("how", "expected"),
    [("sum", 1900.5), ("average", 475.125), ("min", -100), ("max", 1200)],
)
def test_the_whole_column_in_one_figure(how, expected):
    assert _ask(values=["Amount"], how=how).rows == [["All rows", expected]]


def test_counting_needs_no_column_and_several_columns_can_be_added_up_at_once():
    assert _ask(how="count").rows == [["All rows", 5]]
    both = _ask(values=["Amount", "Units"], how="sum")
    assert both.columns == ["", "Sum of Amount", "Sum of Units"]
    assert both.rows == [["All rows", 1900.5, 11]]


def test_only_the_rows_asked_for():
    where = [Filter(column="Region", test="is", value="NORTH")]
    assert _ask(values=["Units"], how="sum", where=where).rows == [["All rows", 5]]
    where = [Filter(column="Amount", test="more_than", value="$400")]
    assert _ask(how="count", where=where).rows == [["All rows", 2]]
    where = [Filter(column="Date", test="after", value="2026-01-31")]
    assert _ask(how="count", where=where).rows == [["All rows", 2]]
    where = [Filter(column="Region", test="contains", value="o")]
    assert _ask(how="count", where=where).rows == [["All rows", 3]]


def test_the_smallest_groups_become_other_so_the_total_stays_right():
    sheet = {"name": "S", "columns": ["Item", "N"], "rows": [[f"i{n}", n] for n in range(1, 11)]}
    top = _ask(sheet, group_by="Item", values=["N"], how="sum", top=3)
    assert top.rows == [["i10", 10], ["i9", 9], ["i8", 8], ["Other (7)", 28]]
    # An average of averages would be wrong, so the rest is only mentioned.
    average = _ask(sheet, group_by="Item", values=["N"], how="average", top=3)
    assert len(average.rows) == 3 and "7 more groups" in average.note


def test_plain_rows_keep_their_columns_and_order():
    rows = _ask(how="rows", columns=["Region", "Units"], sort_by="Units", top=2)
    assert rows.columns == ["Region", "Units"]
    assert rows.rows == [[None, 4], ["North", 3]]
    assert "3 more rows" in rows.note
    assert len(_ask(how="rows").rows) == 5


def test_a_european_column_is_read_as_one():
    sheet = {"name": "S", "columns": ["Betrag"], "rows": [["1.200,50"], ["300,25"], ["1.000"]]}
    assert _ask(sheet, values=["Betrag"], how="sum").rows == [["All rows", 2500.75]]


def test_mixed_currencies_and_unclear_dates_are_pointed_out():
    money = {"name": "S", "columns": ["Pay"], "rows": [["$100"], ["€50"], ["100 USD"]]}
    assert "more than one currency" in _ask(money, values=["Pay"], how="sum").note
    unclear = {"name": "S", "columns": ["Day"], "rows": [["05/01/2026"], ["06/02/2026"]]}
    found = _ask(unclear, group_by="Day", by="month", how="count")
    assert found.rows == [["Jan 2026", 1], ["Feb 2026", 1]] and "day/month" in found.note
    american = {"name": "S", "columns": ["Day"], "rows": [["01/25/2026"], ["02/06/2026"]]}
    found = _ask(american, group_by="Day", by="month", how="count")
    assert found.rows == [["Jan 2026", 1], ["Feb 2026", 1]] and found.note == ""


@pytest.mark.parametrize(
    ("request_", "says"),
    [
        ({"values": ["Profit"], "how": "sum"}, "Date, Region, Amount, Units"),
        ({"how": "sum"}, "values"),
        ({"values": ["Region"], "how": "sum"}, "no numbers"),
        ({"group_by": "Region", "by": "month", "how": "count"}, "no dates"),
        ({"how": "count", "where": [Filter(column="Region", test="is", value="West")]}, "No row"),
    ],
)
def test_a_request_the_sheet_cannot_answer_says_what_to_change(request_, says):
    with pytest.raises(SheetProblem, match=says):
        _ask(**request_)


def test_numbers_in_text_are_compared_by_value():
    assert numbers_of("Raised $1,200 in 2025, up 12.5% to 3.4m") >= {1200, 2025, 12.5, 3.4}
    assert numbers_of("1200.0") == {1200}


@pytest.mark.parametrize(
    "written",
    ["2026-01", "Jan 2026", "January 2026", "Jan-26", "5 Jan 2026", "Jan 5, 2026", "05-Jan-26",
     "2026-01-05 09:30:00", "2026-01-05T09:30:00", "05.01.26", "31/01/2026"],
)  # fmt: skip
def test_dates_are_read_however_they_are_written(written):
    sheet = {"name": "S", "columns": ["When"], "rows": [[written]]}
    assert _ask(sheet, group_by="When", by="month", how="count").rows == [["Jan 2026", 1]]


def test_a_year_column_is_in_order_and_days_are_too():
    years = {"name": "S", "columns": ["Year", "N"], "rows": [[2025, 1], [2024, 9], [2025, 2]]}
    assert _ask(years, group_by="Year", values=["N"]).rows == [["2024", 9], ["2025", 3]]
    assert _ask(years, group_by="Year", by="year", values=["N"]).rows == [["2024", 9], ["2025", 3]]
    days = {"name": "S", "columns": ["Day"], "rows": [["2026-01-06"], ["2026-01-05"], [None]]}
    assert _ask(days, group_by="Day", how="count").rows == [
        ["2026-01-05", 1], ["2026-01-06", 1], ["(empty)", 1],
    ]  # fmt: skip


def test_figures_inside_ids_are_not_figures():
    assert numbers_of("id b77c") == set()
    assert numbers_of("25kg and $3.4m") == {25, 3.4, 3_400_000}
