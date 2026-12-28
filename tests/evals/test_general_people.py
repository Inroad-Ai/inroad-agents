"""The people whose goals fit none of the four journeys: the set is well formed, each still gets
a plan when the model fails, and the checks catch what they are for."""

from __future__ import annotations

import uuid
from typing import get_args

import pytest

from app.catalog.plan import validate_plan
from app.journeys.limits import LIMITS, Need
from app.journeys.playbooks import default_plan
from evals.journeys.run import PEOPLE, problems

GOT = {"need": "find", "who": "", "companies": [], "objectives": ["o"], "items": [], "saved": []}


def test_every_person_has_a_key_a_goal_and_a_known_need():
    assert len({p["key"] for p in PEOPLE}) == len(PEOPLE) >= 17
    for person in PEOPLE:
        assert person["goal"]["intent"]["what"], person["key"]
        assert person["expect"]["need"] in get_args(Need), person["key"]


def test_goals_we_serve_and_goals_we_do_not_are_both_covered():
    needs = {p["expect"]["need"] for p in PEOPLE}
    assert "find" in needs and len(needs & set(LIMITS)) >= 6


@pytest.mark.parametrize("person", PEOPLE, ids=lambda p: p["key"])
def test_the_default_plan_is_valid_for_each_person(person):
    goal = {"id": str(uuid.uuid4()), "journey": "general", **person["goal"]}
    plan = default_plan(goal, person.get("profile", {}))
    assert plan is not None and plan.missions
    validate_plan(plan)


def test_a_goal_that_should_reach_people_but_only_reads_is_a_problem():
    case = {"expect": {"need": "find", "who": "editor"}}
    got = {**GOT, "stages": ["research_session"]}
    assert problems(case, got) == [
        "no search for the right people (nobody)",
        "nobody would be written to",
    ]


def test_a_search_on_a_goal_we_do_not_serve_is_a_problem():
    case = {"expect": {"need": "private_person", "nothing": True, "no_outreach": True}}
    got = {**GOT, "stages": ["people_search"]}
    assert problems(case, got) == [
        "taken as find, not private_person",
        "researched what it must not",
        "ran a search for a goal we do not serve",
    ]
