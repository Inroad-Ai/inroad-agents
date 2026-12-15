"""A role only fits when its place suits the person, as inroad-api's own fit
rules (`match_fit.location_fit`, and so Today) judge it: onsite or hybrid work
in their country, remote for someone open to remote, elsewhere for someone open
to relocating (inroad-api also wants a relocation offer, which agents can't see)."""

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
        (["onsite"], _role(None, None), False),  # inroad-api needs the place known
        (["onsite"], _role("DE", "remote"), False),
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


def test_remote_needs_a_known_home_country():
    profile = {"location": "Somewhere", "work_preference": ["remote"]}
    assert score(_role("US", "remote"), BRIEF, profile)[0] == 0


def test_without_a_profile_place_is_not_judged():
    assert score(_role("US", "onsite"), BRIEF)[0] > 0


@pytest.mark.parametrize(
    ("title", "years", "fits"),
    [
        ("Staff Data Scientist", 8.0, True),
        ("Staff Data Scientist", 5.0, False),
        ("Principal Data Scientist", None, False),  # unknown years: never staff
        ("Senior Data Scientist", 2.0, False),
        ("Senior Data Scientist", None, True),
        ("Junior Data Scientist", 4.0, False),
        ("Junior Data Scientist", 1.0, True),
        ("Data Science Manager, Growth", 9.0, False),  # managing is a different job
    ],
)
def test_seniority_follows_inroad_apis_rule(title, years, fits):
    role = {**_role("DE", "onsite"), "matched_role_title": title}
    profile = {"location": "Berlin, DE", "work_preference": ["onsite"], "experience_years": years}
    brief = Brief(target_roles=["Data Scientist", "Data Science"])
    assert (score(role, brief, profile)[0] > 0) is fits


def test_a_uk_location_is_great_britain_as_postings_say():
    from app.agents.fit_judge.agent import home_country

    assert home_country("London, UK") == "GB"
    profile = {"location": "London, UK", "work_preference": ["onsite"]}
    assert score(_role("GB", "onsite"), BRIEF, profile)[0] > 0
