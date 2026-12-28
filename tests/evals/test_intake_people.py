"""The benchmark people for the first questions: well formed, with enough goals that fit none
of the four journeys, and both prompts that choose a path define the paths the same way."""

from __future__ import annotations

import json
from pathlib import Path
from typing import get_args

import pytest

from app.agents.intake.card import SlotName
from app.agents.intake.rules import OPTION_REASONS
from app.prompts.loader import load_prompt

ROOT = Path(__file__).resolve().parents[2]
PEOPLE = json.loads((ROOT / "evals/intake/personas.json").read_text())
PATHS = (ROOT / "app/prompts/_paths.md").read_text().strip()


def test_every_person_has_an_opening_and_a_known_path():
    assert len({p["key"] for p in PEOPLE}) == len(PEOPLE) >= 35
    for person in PEOPLE:
        assert person["opening"], person["key"]
        assert person["expect"] in {*OPTION_REASONS, ""}, person["key"]
        assert set(person["slots"]) <= set(get_args(SlotName)), person["key"]


def test_goals_of_their_own_kind_are_well_covered():
    assert sum(p["expect"] == "general" for p in PEOPLE) >= 8


@pytest.mark.parametrize(
    ("name", "fields"),
    [
        ("intake", ("card", "asked", "facts", "question", "answer")),
        ("journey_recommender", ("goal", "about", "facts")),
    ],
)
def test_both_prompts_define_the_paths_the_same_way(name, fields):
    assert PATHS in load_prompt(name, **dict.fromkeys(fields, "x")).text
