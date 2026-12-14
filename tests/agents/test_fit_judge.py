"""A role only fits when its place suits the person, as inroad-api's own fit
rules (and so Today) judge it: onsite or hybrid work in their country, remote
only for someone open to remote, anywhere for someone open to relocating."""

from __future__ import annotations

import pytest

from app.agents.fit_judge.agent import Brief, score

BRIEF = Brief(target_roles=["Data Scientist"])


def _role(country: str | None, workplace: str | None) -> dict:
    return {
        "domain": "x.example",
        "matched_role_title": "Senior Data Scientist",
        "country": country,
        "workplace_type": workplace,
        "open_jobs": 1,
    }


@pytest.mark.parametrize(
    ("prefs", "role", "fits"),
    [
        (["onsite"], _role("DE", "onsite"), True),
        (["onsite"], _role("US", "onsite"), False),
        (["onsite"], _role(None, None), True),  # unknown is not proof it doesn't suit
        (["onsite"], _role("US", "remote"), False),
        (["remote"], _role("US", "remote"), True),
        (["remote"], _role("DE", "onsite"), False),
        (["onsite", "relocation"], _role("US", "onsite"), True),
        ([], _role("US", "onsite"), True),
    ],
)
def test_a_role_fits_only_where_the_person_can_work(prefs, role, fits):
    profile = {"location": "Berlin, DE", "work_preference": prefs}
    value, reasons = score(role, BRIEF, profile)
    assert (value > 0) is fits


def test_without_a_profile_place_is_not_judged():
    assert score(_role("US", "onsite"), BRIEF)[0] > 0
