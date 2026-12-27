"""The frozen failure cases are well formed, and their checks catch what they are for."""

from __future__ import annotations

from evals.failures.run import CASES, problems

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
