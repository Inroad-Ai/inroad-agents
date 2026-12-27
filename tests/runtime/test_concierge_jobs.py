"""Ask's job search only offers work the person can take from where they are."""

import json
import uuid
from typing import Any

from app.agents.concierge.tools import TurnDeps, build_tools
from app.context.builder import ContextPack
from app.streaming.emitter import Emitter

SEEKER = {"location": "Lahore, Pakistan", "country": "PK", "work_preference": ["remote"]}


def _job(name: str, country: str | None, locations: list[str], workplace: str | None = "remote"):
    return {
        "domain": f"{name}.example",
        "title": "Backend Engineer",
        "source_url": f"https://{name}.example/job",
        "locations": locations,
        "workplace_type": workplace,
        "country": country,
    }


ABROAD = _job("abroad", "US", ["Remote, Canada", "Remote, United States"], None)
ANYWHERE = _job("anywhere", None, ["Remote - Worldwide"], None)
LOCAL = _job("local", "PK", ["Lahore"])


class _Sourcing:
    def __init__(self, jobs: list[dict[str, Any]]) -> None:
        self.jobs = jobs
        self.calls: list[dict[str, Any]] = []

    async def search_jobs(self, *, q, country=None, remote=False, limit=20):
        self.calls.append({"country": country, "remote": remote})
        return [j for j in self.jobs if not country or j["country"] == country]

    async def company(self, domain: str) -> dict[str, Any]:
        return {"domain": domain, "open_jobs": self.jobs}


class _Tools:
    def __init__(self, jobs: list[dict[str, Any]]) -> None:
        self.sourcing = _Sourcing(jobs)


async def _call(name, args, jobs, db_session, redis, log, profile=SEEKER) -> dict[str, Any]:
    user = uuid.uuid4()
    deps = TurnDeps(
        user_id=user,
        db=db_session,
        redis=redis,
        tools=_Tools(jobs),  # type: ignore[arg-type]
        pack=ContextPack(user_id=user, profile=profile, goals=[], saved_domains=frozenset()),
        emitter=Emitter(log, "turn:j1"),
    )
    tool = next(t for t in build_tools(deps) if t.name == name)
    return json.loads(await tool.ainvoke(args))


def _listed(out: dict[str, Any], key: str = "jobs") -> dict[str, str]:
    return {j["domain"]: j["note"] for j in out[key]}


async def test_widening_the_country_never_offers_work_they_cannot_take(db_session, redis, log):
    out = await _call(
        "search_jobs",
        {"role": "backend", "country": "PK", "remote_only": True},
        [ABROAD, ANYWHERE],
        db_session,
        redis,
        log,
    )

    assert _listed(out) == {"anywhere.example": ""}
    assert out["left_out"] == 1


async def test_nothing_open_to_them_is_said_not_filled_from_elsewhere(db_session, redis, log):
    out = await _call("search_jobs", {"role": "backend"}, [ABROAD], db_session, redis, log)

    assert out["jobs"] == []
    assert out["left_out"] == 1
    assert "nothing open to them" in out["say"]


async def test_another_country_they_ask_about_is_listed_and_flagged(db_session, redis, log):
    out = await _call(
        "search_jobs", {"role": "backend", "country": "US"}, [ABROAD], db_session, redis, log
    )

    assert _listed(out) == {"abroad.example": "outside what they said they can take"}


async def test_places_left_out_never_appear_in_a_search(db_session, redis, log):
    profile = {**SEEKER, "excluded_places": ["north_america"]}

    out = await _call(
        "search_jobs", {"role": "backend"}, [ABROAD, LOCAL], db_session, redis, log, profile
    )

    assert _listed(out) == {"local.example": ""}


async def test_relocation_keeps_work_abroad_with_its_condition(db_session, redis, log):
    profile = {**SEEKER, "work_preference": ["remote", "relocation"]}

    out = await _call("search_jobs", {"role": "backend"}, [ABROAD], db_session, redis, log, profile)

    assert _listed(out) == {"abroad.example": "only if they offer relocation and a visa"}


async def test_with_no_stated_preference_a_known_home_still_applies(db_session, redis, log):
    profile = {"location": "Lahore, Pakistan", "country": "PK"}

    out = await _call(
        "search_jobs", {"role": "backend"}, [ABROAD, LOCAL], db_session, redis, log, profile
    )

    assert _listed(out) == {"local.example": ""}


async def test_a_company_s_open_roles_are_marked(db_session, redis, log):
    out = await _call(
        "get_company", {"domain": "abroad.example"}, [ABROAD, LOCAL], db_session, redis, log
    )

    assert _listed(out, "open_jobs") == {
        "abroad.example": "outside what they said they can take",
        "local.example": "",
    }


BEGINNER = {**SEEKER, "target_roles": ["Backend Engineer"], "experience_years": None}


def _titled(name: str, title: str) -> dict[str, Any]:
    return {**_job(name, "PK", ["Lahore"]), "title": title}


LEVELS = [
    _titled("staff", "Staff Backend Engineer"),
    _titled("senior", "Senior Backend Engineer"),
    _titled("plain", "Backend Engineer"),
]


async def test_no_work_history_means_no_staff_roles_and_senior_ones_last(db_session, redis, log):
    out = await _call("search_jobs", {"role": "backend"}, LEVELS, db_session, redis, log, BEGINNER)

    assert [j["domain"] for j in out["jobs"]] == ["plain.example", "senior.example"]
    assert "no work history" in out["jobs"][1]["note"]
    assert out["left_out"] == 1


async def test_a_level_they_search_for_by_name_is_shown(db_session, redis, log):
    out = await _call(
        "search_jobs", {"role": "staff engineer"}, LEVELS, db_session, redis, log, BEGINNER
    )

    assert _listed(out)["staff.example"] == ""


async def test_known_experience_sets_the_level(db_session, redis, log):
    profile = {**BEGINNER, "experience_years": 1.0}

    out = await _call("search_jobs", {"role": "backend"}, LEVELS, db_session, redis, log, profile)

    assert list(_listed(out)) == ["plain.example"]
