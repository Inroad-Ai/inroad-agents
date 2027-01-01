"""A role only fits when its place suits the person, as inroad-api's own fit
rules (`match_fit.location_fit`, and so Today) judge it: onsite or hybrid work
in their country, remote for someone open to remote, elsewhere for someone open
to relocating (inroad-api also wants a relocation offer, which agents can't see)."""

from __future__ import annotations

import uuid

import pytest

from app.agents.fit_judge.agent import ELSEWHERE, Brief, level_fits, run, score
from app.catalog.base import MissionContext

BRIEF = Brief(target_roles=["Data Scientist"])


def _role(country: str | None, workplace: str | None, locations: list[str] | None = None) -> dict:
    return {
        "locations": locations or [],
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
        (["onsite"], _role(None, None), False),  # a known home, and the role is nowhere near it
        (["onsite"], _role("DE", "remote"), False),
        (["onsite"], _role("US", "remote"), False),
        (["remote"], _role("DE", "remote"), True),
        (["remote"], _role("US", "remote"), False),  # remote, but only open to the US
        (["remote"], _role("DE", "onsite"), False),
        (["onsite", "relocation"], _role("US", "onsite"), True),
        ([], _role("US", "onsite"), True),
    ],
)
def test_a_role_fits_only_where_the_person_can_work(prefs, role, fits):
    profile = {"location": "Berlin, DE", "work_preference": prefs}
    value, reasons = score(role, BRIEF, profile)
    assert (value > 0) is fits


def test_a_remote_role_fits_a_remote_person_with_no_location():
    profile = {"location": None, "work_preference": ["remote"]}
    assert score(_role("US", "remote"), BRIEF, profile)[0] > 0
    assert score(_role("US", "onsite"), BRIEF, profile)[0] == 0  # not what they asked for


def test_an_onsite_person_with_no_location_keeps_the_role_and_is_told_why():
    profile = {"location": None, "work_preference": ["onsite"]}
    value, reasons = score(_role("DE", "onsite"), BRIEF, profile)
    assert value > 0 and "Add your location to check the place" in reasons
    assert score(_role("DE", "remote"), BRIEF, profile)[0] == 0  # remote is not what they asked for


def test_a_known_location_adds_no_location_reason():
    profile = {"location": "Berlin, DE", "work_preference": ["onsite"]}
    assert (
        "Add your location to check the place"
        not in score(_role("DE", "onsite"), BRIEF, profile)[1]
    )


def test_without_a_profile_place_is_not_judged():
    assert score(_role("US", "onsite"), BRIEF)[0] > 0


@pytest.mark.parametrize(
    ("title", "years", "fits"),
    [
        ("Staff Data Scientist", 8.0, True),
        ("Staff Data Scientist", 5.0, False),
        ("Principal Data Scientist", None, True),  # unknown years: kept, not guessed at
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


@pytest.mark.parametrize(
    ("title", "years", "targets", "fits"),
    [
        ("Experienced Data Analyst", 1.0, ["Data Analyst"], False),
        ("Experienced Data Analyst", 2.5, ["Data Analyst"], True),
        ("Snr Data Analyst", 1.0, ["Data Analyst"], False),
        ("Snr Data Analyst", 5.0, ["Data Analyst"], True),
        ("Data Analyst Team Leader", 1.0, ["Data Analyst"], False),
        ("Data Analyst Team Leader", 5.0, ["Data Analyst"], True),
        ("Retail Team Leader", 1.0, ["Retail Team Leader"], True),  # they asked for it
        ("Lead Generation Assistant", 1.0, ["Marketing Assistant"], True),  # not a lead role
        ("Lead Data Analyst", 1.0, ["Data Analyst"], False),
        ("Staff Nurse", 4.0, ["Registered Nurse"], True),  # the ordinary grade for a nurse
        ("Staff Engineer", 4.0, ["Software Engineer"], False),
    ],
)
def test_a_title_above_their_level_is_not_theirs(title, years, targets, fits):
    assert level_fits(title, {"experience_years": years, "target_roles": targets}) is fits


@pytest.mark.parametrize(
    "title",
    [
        "Data Analyst Manager",
        "Manager of Data Analytics",
        "Data Analytics and Insights Manager",
        "Business Intelligence Manager",
    ],
)
@pytest.mark.parametrize("years", [1.0, 5.0, None])
def test_managing_analysts_is_not_an_analyst_job(title, years):
    profile = {"experience_years": years, "target_roles": ["Data Analyst"]}
    assert not level_fits(title, profile)
    assert level_fits(title, {"experience_years": 5.0, "target_roles": [title]})


@pytest.mark.parametrize(
    ("target", "title", "fits"),
    [
        ("Store Manager", "Store Manager, Lahore", True),
        ("Account Manager", "Senior Account Manager, Retail", True),
        ("Account Manager", "Engineering Manager - Account Verification", False),
        ("Product Manager", "Group Product Manager, Finance Technology", True),
        ("Senior Product Manager", "Product Manager, Growth", True),
        ("QA Manager", "QA Manager, Mobile Apps", True),
        ("Product Manager", "Engineering Manager, Product", False),
        ("Product Manager", "QA Manager, Payments", False),
        ("Product Designer", "Product Manager, Design", False),
    ],
)
def test_a_manager_job_is_theirs_only_when_the_title_names_it(target, title, fits):
    assert level_fits(title, {"experience_years": 5.0, "target_roles": [target]}) is fits


@pytest.mark.parametrize(
    "title",
    [
        "Experienced Data Analyst",
        "Senior Data Analyst",
        "Snr Data Analyst",
        "Lead Data Analyst",
        "Staff Data Analyst",
        "Head of Data",
        "Data Analyst Team Leader",
    ],
)
def test_only_junior_targets_mean_starting_out_when_no_work_is_dated(title):
    junior = {"experience_years": None, "target_roles": ["Junior Data Analyst"]}
    mixed = {"experience_years": None, "target_roles": ["Junior Data Analyst", "Data Analyst"]}
    assert not level_fits(title, junior)
    assert level_fits(title, mixed)


def test_a_uk_location_is_great_britain_as_postings_say():
    from app.agents.fit_judge.agent import home_country

    assert home_country("London, UK") == "GB"
    profile = {"location": "London, UK", "work_preference": ["onsite"]}
    assert score(_role("GB", "onsite"), BRIEF, profile)[0] > 0


def _ctx(profile: dict, saved: frozenset[str] = frozenset()) -> MissionContext:
    return MissionContext(
        user_id=uuid.uuid4(),
        goal={},
        profile=profile,
        saved_domains=saved,
        sourcing=None,  # type: ignore[arg-type]
        api=None,  # type: ignore[arg-type]
    )


def _job(domain: str, title: str, workplace: str, **extra) -> dict:
    return {
        "domain": domain,
        "source": f"https://{domain}/jobs",
        "matched_role_title": title,
        "workplace_type": workplace,
        "country": "US",
        "open_jobs": 1,
        **extra,
    }


async def test_a_remote_only_person_with_no_location_keeps_the_remote_jobs():
    jobs = [_job(f"r{i}.example", "Senior Backend Engineer", "remote") for i in range(12)]
    jobs += [_job(f"o{i}.example", "Senior Backend Engineer", "onsite") for i in range(8)]
    profile = {
        "location": None,
        "work_preference": ["remote"],
        "target_roles": ["Backend Engineer"],
    }

    result = await run(_ctx(profile), Brief(target_roles=["Backend Engineer"], limit=3), jobs)

    assert len(result.items) == 3
    assert all(i["workplace_type"] == "remote" for i in result.items)


async def test_it_counts_why_each_item_was_dropped():
    brief = Brief(target_roles=["Backend Engineer"], terms=["fintech"])
    profile = {
        "location": "Berlin, DE",
        "work_preference": ["onsite"],
        "experience_years": 5.0,
    }
    inputs = [
        _job("kept.example", "Backend Engineer", "onsite", country="DE"),
        _job("saved.example", "Backend Engineer", "onsite", country="DE"),
        _job("nosource.example", "Backend Engineer", "onsite", country="DE", source=None),
        _job("abroad.example", "Backend Engineer", "onsite", country="US"),
        _job("staff.example", "Staff Backend Engineer", "onsite", country="DE"),
        _job("words.example", "Pastry Chef", "onsite", country="DE"),
    ]

    result = await run(_ctx(profile, frozenset({"saved.example"})), brief, inputs)

    assert [i["domain"] for i in result.items] == ["kept.example"]
    assert result.extra["dropped"] == {
        "already_saved": 1,
        "no_source": 1,
        "excluded_place": 0,
        "place": 1,
        "level": 1,
        "title_words": 1,
        "below_floor": 0,
    }


async def test_the_goals_place_decides_not_where_the_person_lives():
    # Based in Pakistan, searching Canada: the goal says where to look.
    profile = {"location": "Karachi, PK", "work_preference": ["onsite"]}
    goal = {"intent": {"location": "Toronto, CA", "work_preference": ["onsite"]}}
    jobs = [
        _job("ca.example", "Backend Engineer", "onsite", country="CA"),
        _job("pk.example", "Backend Engineer", "onsite", country="PK"),
    ]
    brief = Brief(target_roles=["Backend Engineer"])

    ctx = _ctx(profile)
    ctx.goal = goal
    result = await run(ctx, brief, jobs)

    assert [i["domain"] for i in result.items] == ["ca.example"]
    assert result.extra["dropped"]["place"] == 1


async def test_a_goal_with_no_place_falls_back_to_the_profile():
    profile = {"location": "Karachi, PK", "work_preference": ["onsite"]}
    jobs = [_job("pk.example", "Backend Engineer", "onsite", country="PK")]

    ctx = _ctx(profile)
    ctx.goal = {"intent": {"location": None, "work_preference": []}}
    result = await run(ctx, Brief(target_roles=["Backend Engineer"]), jobs)

    assert [i["domain"] for i in result.items] == ["pk.example"]


async def test_other_places_are_the_fallback_when_nothing_fits_at_home():
    profile = {"location": "Berlin, DE", "work_preference": ["onsite"]}
    brief = Brief(target_roles=["Backend Engineer"])
    abroad = [_job("us.example", "Backend Engineer", "onsite", country="US")]

    result = await run(_ctx(profile), brief, abroad)

    assert [i["domain"] for i in result.items] == ["us.example"]
    assert ELSEWHERE in result.items[0]["fit_reasons"]
    assert result.extra["dropped"]["place"] == 0


async def test_other_places_are_left_out_when_something_fits_at_home():
    profile = {"location": "Berlin, DE", "work_preference": ["onsite"]}
    brief = Brief(target_roles=["Backend Engineer"])
    jobs = [
        _job("us.example", "Backend Engineer", "onsite", country="US"),
        _job("de.example", "Backend Engineer", "onsite", country="DE"),
    ]

    result = await run(_ctx(profile), brief, jobs)

    assert [i["domain"] for i in result.items] == ["de.example"]
    assert result.extra["dropped"]["place"] == 1


async def test_a_remote_only_person_still_does_not_get_onsite_jobs_as_a_fallback():
    profile = {"location": "Berlin, DE", "work_preference": ["remote"]}
    jobs = [_job("us.example", "Backend Engineer", "onsite", country="US")]

    result = await run(_ctx(profile), Brief(target_roles=["Backend Engineer"]), jobs)

    assert result.items == [] and result.extra["dropped"]["place"] == 1


def _kept(result) -> list[str]:
    return [i["domain"] for i in result.items]


async def test_places_the_person_left_out_are_never_shown():
    profile = {
        "location": "Berlin, DE",
        "work_preference": ["onsite", "remote"],
        "excluded_places": ["IL", "middle_east"],
    }
    jobs = [
        _job("il.example", "Backend Engineer", "onsite", country="IL"),
        _job("ae.example", "Backend Engineer", "remote", country="AE"),  # a region they left out
        _job("de.example", "Backend Engineer", "onsite", country="DE"),
    ]

    result = await run(_ctx(profile), Brief(target_roles=["Backend Engineer"]), jobs)

    assert _kept(result) == ["de.example"]
    assert result.extra["dropped"]["excluded_place"] == 2


async def test_the_fallback_never_picks_a_place_that_was_left_out():
    profile = {"location": "Berlin, DE", "work_preference": ["onsite"], "excluded_places": ["IL"]}
    jobs = [_job("il.example", "Backend Engineer", "onsite", country="IL")]

    result = await run(_ctx(profile), Brief(target_roles=["Backend Engineer"]), jobs)

    assert result.items == []


async def test_what_the_goal_leaves_out_adds_to_what_the_profile_leaves_out():
    profile = {"location": "Berlin, DE", "work_preference": ["onsite"], "excluded_places": ["IL"]}
    ctx = _ctx(profile)
    ctx.goal = {"intent": {"excluded_places": ["US"]}}
    jobs = [
        _job("il.example", "Backend Engineer", "onsite", country="IL"),
        _job("us.example", "Backend Engineer", "onsite", country="US"),
        _job("fr.example", "Backend Engineer", "onsite", country="FR"),
    ]

    result = await run(ctx, Brief(target_roles=["Backend Engineer"]), jobs)

    assert _kept(result) == ["fr.example"]


async def test_the_fallback_stays_inside_the_regions_the_person_chose():
    profile = {"location": "Karachi, PK", "work_preference": ["onsite"], "regions": ["canada"]}
    jobs = [
        _job("ca.example", "Backend Engineer", "onsite", country="CA"),
        _job("us.example", "Backend Engineer", "onsite", country="US"),
    ]

    result = await run(_ctx(profile), Brief(target_roles=["Backend Engineer"]), jobs)

    assert _kept(result) == ["ca.example"]


async def test_relocation_means_the_chosen_regions_not_anywhere():
    profile = {"location": "Karachi, PK", "work_preference": ["relocation"], "regions": ["europe"]}
    jobs = [
        _job("de.example", "Backend Engineer", "onsite", country="DE"),
        _job("us.example", "Backend Engineer", "onsite", country="US"),
    ]

    result = await run(_ctx(profile), Brief(target_roles=["Backend Engineer"]), jobs)

    assert _kept(result) == ["de.example"]


async def test_worldwide_or_no_regions_means_anywhere_not_left_out():
    for regions in ([], ["worldwide"]):
        profile = {"location": "Karachi, PK", "work_preference": ["relocation"], "regions": regions}
        jobs = [_job("us.example", "Backend Engineer", "onsite", country="US")]
        result = await run(_ctx(profile), Brief(target_roles=["Backend Engineer"]), jobs)
        assert _kept(result) == ["us.example"]


@pytest.mark.parametrize(
    ("role", "fits"),
    [
        (_role("DE", "remote"), True),  # in their own country
        (_role("US", "remote"), False),  # open to the US only
        (_role(None, "remote"), True),  # nothing restricts it
        (_role("US", "remote", ["Remote - Worldwide"]), True),
        (_role("US", "remote", ["Remote (EMEA)"]), True),  # Europe covers Germany
        (_role("US", "remote", ["Remote (APAC)"]), False),
        (_role("US", "remote", ["Remote, US only"]), False),
    ],
)
def test_a_remote_role_must_be_open_to_where_the_person_works_from(role, fits):
    profile = {"location": "Berlin, DE", "work_preference": ["remote"]}
    assert (score(role, BRIEF, profile)[0] > 0) is fits


def test_with_no_place_to_work_from_any_remote_role_fits():
    profile = {"location": None, "work_preference": ["remote"]}
    for role in (_role("US", "remote"), _role("PK", "remote", ["Remote, US only"])):
        assert score(role, BRIEF, profile)[0] > 0


async def test_the_goals_remote_place_decides_where_remote_roles_must_be_open():
    profile = {"location": "Karachi, PK", "work_preference": ["remote"]}
    ctx = _ctx(profile)
    ctx.goal = {"intent": {"location": "Toronto, CA", "work_preference": ["remote"]}}
    jobs = [
        _job("ca.example", "Backend Engineer", "remote", country="CA"),
        _job("us.example", "Backend Engineer", "remote", country="US"),
    ]

    result = await run(ctx, Brief(target_roles=["Backend Engineer"]), jobs)

    assert [i["domain"] for i in result.items] == ["ca.example"]


def test_place_reads_the_country_inroad_api_worked_out():
    from app.agents.fit_judge.agent import _profile_for_goal, country_of, place_check

    onsite = {"work_preference": ["onsite"], "location": "Lahore, Pakistan"}
    role = {"country": "PK", "workplace_type": "onsite"}
    assert place_check(role, onsite) == "unknown"
    assert place_check(role, {**onsite, "country": "PK"}) == "fits"
    assert country_of({"country": "UK"}) == "GB" and country_of({"country": "pk"}) is None
    assert country_of({"location": "Berlin, DE"}) == "DE"

    ctx = MissionContext(
        user_id=uuid.uuid4(),
        goal={"id": "g", "country": "AE", "intent": {"location": "Dubai"}},
        profile={**onsite, "country": "PK"},
        saved_domains=frozenset(),
        sourcing=None,  # type: ignore[arg-type]
        api=None,  # type: ignore[arg-type]
    )
    assert country_of(_profile_for_goal(ctx)) == "AE"
