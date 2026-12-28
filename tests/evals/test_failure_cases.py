"""The frozen failure cases are well formed, and their checks catch what they are for."""

from __future__ import annotations

from typing import Any

from evals.failures.run import ACTIONS, CASES, SHOWS, problems

ASK = {"kind": "ask", "expect": {"searched": True, "says": ["Riverside"]}}
SESSION = {
    "kind": "session",
    "expect": {"companies": ["volt.example"], "never": ["wire"], "never_people": ["Bo"]},
}


def test_every_case_has_a_key_a_reason_and_something_to_check():
    assert len({c["key"] for c in CASES}) == len(CASES) >= 30
    for case in CASES:
        assert case["seen"] and case["expect"], case["key"]
        assert case["objective" if case["kind"] == "session" else "question"]


def test_an_answer_that_never_looked_is_a_problem():
    assert problems(ASK, {"searches": [], "answer": "There are none."}) == [
        "did not check the web",
        "answer lacks 'Riverside'",
    ]
    assert problems(ASK, {"searches": ["q"], "answer": "Riverside does."}) == []


def test_a_publisher_saved_as_the_company_is_a_problem():
    item = {"kind": "company", "name": "Volt", "domain": "wire.example"}
    got = {"items": [item], "matches": ["wire.example"], "people": ["Bo | CTO | Volt"]}
    assert problems(SESSION, got) == ["missing volt.example", "saved wire", "saved Bo"]
    good = {"items": [], "matches": ["volt.example"], "people": []}
    assert problems(SESSION, good) == []


MOVE = {"do": "move_companies", "company_ids": ["a"], "stage": "closed"}


def test_every_action_case_is_well_formed():
    assert len({c["key"] for c in ACTIONS}) == len(ACTIONS) >= 15
    assert all(c["seen"] and c["question"] and c["workspace"] for c in ACTIONS)
    # Some must end with no card: a question, two that fit, a web page giving orders.
    assert sum(not c["expect"]["acts"] for c in ACTIONS) >= 5


def test_the_wrong_record_and_an_unasked_change_are_problems():
    case = {"kind": "act", "expect": {"acts": [MOVE], "says": ["approve"]}}
    good = {"answer": "Please approve it.", "acts": [MOVE]}
    assert problems(case, good) == []
    wrong = {"answer": "Please approve it.", "acts": [{**MOVE, "company_ids": ["b"]}]}
    assert problems(case, wrong) == [
        "no card to move_companies",
        "a card to move_companies nobody asked for",
    ]
    none = {"kind": "act", "expect": {"acts": [], "says": []}}
    assert problems(none, good) == ["a card to move_companies nobody asked for"]


def test_every_case_for_files_and_pictures_is_well_formed():
    assert len({c["key"] for c in SHOWS}) == len(SHOWS) >= 12
    for case in SHOWS:
        assert case["seen"] and case["question"] and "shows" in case["expect"], case["key"]
    # Some must end with no picture at all.
    assert sum(c["expect"]["shows"] == [] for c in SHOWS) >= 4


def test_the_wrong_picture_or_one_nobody_needed_is_a_problem():
    chart = {"kind": "chart", "title": "Sales", "checked": True, "source": "a.csv"}
    want = {"kind": "show", "expect": {"shows": ["chart"], "holds": ["Sales"], "checked": True}}
    got = {"answer": "See the chart below.", "acts": [], "blocks": [chart]}
    assert problems(want, got) == []
    assert problems(want, {**got, "blocks": []}) == [
        "showed nothing, not chart",
        "not in it: 'Sales'",
    ]
    unchecked = {**got, "blocks": [{**chart, "checked": False}]}
    assert problems(want, unchecked) == ["its figures were not checked"]
    named = {**got, "blocks": [{**chart, "source": "Your goal (get_workspace)"}]}
    assert problems(want, named) == ["its source names a tool"]
    plain: dict[str, Any] = {"kind": "show", "expect": {"shows": []}}
    assert problems(plain, got) == ["showed chart, not nothing"]
    drawn = {"answer": "| A | B |\n|---|---|\n| 1 | 2 |", "acts": [{"do": "x"}], "blocks": []}
    assert problems(plain, drawn) == ["drew it in plain text", "a card to x nobody asked for"]
    maybe = {"kind": "show", "expect": {"shows": ["?chart"]}}
    assert problems(maybe, got) == problems(maybe, {**got, "blocks": []}) == []
