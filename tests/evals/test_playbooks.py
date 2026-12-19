"""Eval set (evals/people.json): for sample people per journey, the default
plan has the expected shape, uses the person's own words, and is valid.
Runs in CI with no model and no network. A planner eval against a real
model is `python -m evals.run_planner` (local, by hand)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.catalog.plan import validate_plan
from app.journeys.playbooks import default_plan

PEOPLE = json.loads((Path(__file__).resolve().parents[2] / "evals" / "people.json").read_text())


@pytest.mark.parametrize("person", PEOPLE, ids=[p["name"] for p in PEOPLE])
def test_default_plan_shape(person):
    goal = {"id": "g", **person["goal"]}
    plan = validate_plan(default_plan(goal, {}))
    expect = person["expect"]
    assert [m.agent for m in plan.missions] == expect["agents"]
    words = json.dumps([m.brief for m in plan.missions])
    for term in expect["terms_include"]:
        assert term in words
    if "remote" in expect:
        assert plan.missions[0].brief["remote"] is expect["remote"]


def test_every_playbook_saves_its_fits_last():
    # Saved matches are what Today, the research and the day's drafts work from.
    for person in PEOPLE:
        plan = default_plan({"id": "g", **person["goal"]}, {})
        assert plan.missions[-1].agent == "match_saver"
        assert plan.missions[-1].after == [plan.missions[-2].id]
        assert plan.missions[-2].agent == "fit_judge"


@pytest.mark.parametrize(
    ("prefs", "country"),
    [
        (["onsite"], "DE"),
        (["hybrid", "onsite"], "DE"),
        (["remote"], None),
        (["onsite", "relocation"], None),
    ],
)
def test_roles_are_searched_where_the_person_can_work(prefs, country):
    goal = {
        "id": "g",
        "journey": "job_seeker",
        "title": "Data job",
        "intent": {"target_roles": ["Data Scientist"], "work_preference": prefs},
    }
    plan = default_plan(goal, {"location": "Berlin, DE"})
    assert plan.missions[0].brief.get("country") == country


def test_companies_are_searched_where_an_onsite_person_lives():
    goal = {
        "id": "g",
        "journey": "job_seeker",
        "title": "Data job",
        "intent": {"target_roles": ["Data Scientist"], "work_preference": ["onsite"]},
    }
    plan = default_plan(goal, {"location": "Berlin, DE"})
    assert plan.missions[1].agent == "company_scout"
    assert plan.missions[1].brief.get("country") == "DE"


def test_the_country_inroad_api_worked_out_is_used_for_any_place_name():
    """ "Lahore, Pakistan" or "London" carry no code; inroad-api sends the country."""
    goal = {
        "id": "g",
        "journey": "job_seeker",
        "title": "Nurse job",
        "intent": {"target_roles": ["ICU Nurse"], "work_preference": ["onsite"]},
    }
    plan = default_plan(goal, {"location": "Lahore, Pakistan", "country": "PK"})
    assert plan.missions[0].brief.get("country") == "PK"

    moving = {**goal, "country": "AE", "intent": {**goal["intent"], "location": "Dubai"}}
    assert (
        default_plan(moving, {"location": "Lahore", "country": "PK"})
        .missions[0]
        .brief.get("country")
        == "AE"
    )
