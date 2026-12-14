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


def test_saver_only_ever_runs_after_fit():
    for person in PEOPLE:
        plan = default_plan({"id": "g", **person["goal"]}, {})
        order = [m.agent for m in plan.missions]
        if "match_saver" in order:
            assert order.index("fit_judge") < order.index("match_saver")
