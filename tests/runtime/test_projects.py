"""A project runs in the background step by step (find, research, people,
draft), stops for the person's approval at review, and never sends anything.
Each step is safe to run again, so a restart picks up where it stopped."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from app.projects import repository, service
from tests.runtime.fakes import FakeApi, FakeSourcing


class _Arq:
    def __init__(self) -> None:
        self.jobs: list[tuple[Any, ...]] = []

    async def enqueue_job(self, name: str, *args: Any, **kwargs: Any) -> None:
        self.jobs.append((name, *args, kwargs.get("_defer_by")))


class _Api(FakeApi):
    def __init__(
        self, researched: bool = True, research: str = "done", people: str = "no_key"
    ) -> None:
        super().__init__(uuid.uuid4())
        self.researched = researched
        self.research = research
        self.people = people
        self.drafted: list[list[str]] = []
        self.research_requests: list[list[str]] = []
        self.people_requests: list[list[str]] = []

    async def company_status(self, user_id: uuid.UUID, goal_id: Any, domains: list[str]):
        return [
            {
                "domain": d,
                "researched": self.researched,
                "research": self.research,
                "has_contact": d != "b.example",
            }
            for d in domains
        ]

    async def request_research(self, user_id: uuid.UUID, goal_id: Any, domains: list[str]):
        self.research_requests.append(list(domains))
        return list(domains)

    async def find_people(self, user_id: uuid.UUID, goal_id: Any, domains: list[str]):
        self.people_requests.append(list(domains))
        return [{"domain": d, "outcome": self.people} for d in domains]

    async def draft_today(self, user_id, goal_id, limit, domains=None):
        self.drafted.append(list(domains or []))
        return [{"domain": d, "kind": "reach_out", "sequence_index": 0} for d in domains or []]


FOUND = [
    {"domain": "a.example", "name": "A", "fit_score": 80},
    {"domain": "b.example", "name": "B", "fit_score": 70},
]


@pytest.fixture
def found(monkeypatch):
    async def search(db, log, project, capability, request):
        return list(FOUND)

    monkeypatch.setattr(service, "_run_search", search)


def _goal(journey: str = "job_seeker") -> dict[str, Any]:
    return {"id": str(uuid.uuid4()), "journey": journey, "title": "Backend job", "status": "active"}


async def _run(db, log, redis, api, project, limit=10) -> list[str]:
    outcomes: list[str] = []
    for _ in range(limit):
        outcome = await service.advance(db, log, redis, api, FakeSourcing(), project)
        outcomes.append(outcome)
        if outcome != "next":
            break
    return outcomes


async def test_a_project_walks_every_step_and_stops_for_review(db_session, log, redis, found):
    user, arq, api = uuid.uuid4(), _Arq(), _Api()
    project = await service.create(
        db_session,
        arq,
        redis,
        user_id=user,
        goal=_goal(),
        request="Find 2 more like Acme",
        capability="c",
    )
    assert arq.jobs[0][:3] == ("run_project_job", str(project.id), str(user))

    assert (await _run(db_session, log, redis, api, project))[-1] == "stop"

    assert (project.status, project.step) == ("waiting", "review")
    assert api.drafted == [["a.example"]]  # only where research found a person
    assert "1 draft" in (project.note or "") and "Review" in (project.note or "")


async def test_research_is_asked_for_every_company_once_and_waited_on_while_queued(
    db_session, log, redis, found
):
    user, api = uuid.uuid4(), _Api(researched=False, research="queued")
    project = await service.create(
        db_session, _Arq(), redis, user_id=user, goal=_goal(), request="x", capability="c"
    )
    assert (await _run(db_session, log, redis, api, project))[-1] == "later"
    assert (await _run(db_session, log, redis, api, project))[-1] == "later"
    assert project.step == "research" and project.status == "running"
    assert api.research_requests == [["a.example", "b.example"]]  # asked once, for all


async def test_research_that_could_not_be_read_does_not_hold_the_project(
    db_session, log, redis, found
):
    user, api = uuid.uuid4(), _Api(researched=False, research="failed")
    project = await service.create(
        db_session, _Arq(), redis, user_id=user, goal=_goal(), request="x", capability="c"
    )
    await _run(db_session, log, redis, api, project)
    assert project.step == "review"


async def test_people_are_looked_up_where_the_site_named_no_one(db_session, log, redis, found):
    user, api = uuid.uuid4(), _Api(people="found")
    project = await service.create(
        db_session, _Arq(), redis, user_id=user, goal=_goal(), request="x", capability="c"
    )
    await _run(db_session, log, redis, api, project)
    assert api.people_requests == [["b.example"]]  # a.example already had someone
    assert api.drafted == [["a.example", "b.example"]]


async def test_without_hunter_the_project_says_how_to_find_people(db_session, log, redis, found):
    user, api = uuid.uuid4(), _Api(people="no_key")
    project = await service.create(
        db_session, _Arq(), redis, user_id=user, goal=_goal(), request="x", capability="c"
    )
    await _run(db_session, log, redis, api, project)
    note = project.note or ""
    assert "Hunter" in note and "Integrations" in note


async def test_a_paused_project_does_not_move_until_resumed(db_session, log, redis, found):
    user, arq, api = uuid.uuid4(), _Arq(), _Api()
    project = await service.create(
        db_session, arq, redis, user_id=user, goal=_goal(), request="x", capability="c"
    )
    await service.pause(db_session, user_id=user, project_id=project.id)
    assert await service.advance(db_session, log, redis, api, FakeSourcing(), project) == "stop"
    assert project.step == "find"

    await service.resume(
        db_session, arq, redis, user_id=user, project_id=project.id, capability="c2"
    )
    assert project.status == "running" and arq.jobs[-1][0] == "run_project_job"


async def test_approval_only_finishes_a_waiting_project(db_session, log, redis, found):
    user, api = uuid.uuid4(), _Api()
    project = await service.create(
        db_session, _Arq(), redis, user_id=user, goal=_goal(), request="x", capability="c"
    )
    assert await service.approve(db_session, user_id=user, project_id=project.id) is None
    await _run(db_session, log, redis, api, project)
    approved = await service.approve(db_session, user_id=user, project_id=project.id)
    assert approved is not None and approved.status == "done" and approved.approved_at


async def test_a_founder_project_saves_customers_and_goes_to_review(db_session, log, redis, found):
    user, api = uuid.uuid4(), _Api()
    project = await service.create(
        db_session, _Arq(), redis, user_id=user, goal=_goal("founder"), request="x", capability="c"
    )
    await _run(db_session, log, redis, api, project)
    assert (project.status, project.step) == ("waiting", "review") and api.drafted == []


async def test_without_a_capability_the_project_waits_for_resume(db_session, log, redis, found):
    user = uuid.uuid4()
    project = await service.create(
        db_session, _Arq(), redis, user_id=user, goal=_goal(), request="x", capability="c"
    )
    await redis.flushdb()
    assert await service.advance(db_session, log, redis, _Api(), FakeSourcing(), project) == "stop"
    assert project.status == "paused" and "Resume" in (project.note or "")


async def test_a_project_is_only_its_owners(db_session, redis, found):
    user = uuid.uuid4()
    project = await service.create(
        db_session, _Arq(), redis, user_id=user, goal=_goal(), request="x", capability="c"
    )
    assert await repository.get(db_session, user_id=uuid.uuid4(), project_id=project.id) is None
    assert [p.id for p in await repository.list_for_user(db_session, user_id=user)] == [project.id]


async def test_a_running_project_is_picked_up_again_after_a_restart(db_session, redis, found):
    from app.jobs import run_project

    user, arq = uuid.uuid4(), _Arq()
    project = await service.create(
        db_session, arq, redis, user_id=user, goal=_goal(), request="x", capability="c"
    )
    await service.create(
        db_session, _Arq(), redis, user_id=user, goal=_goal(), request="y", capability="c"
    )
    await service.pause(db_session, user_id=user, project_id=project.id)
    again = _Arq()

    assert await run_project.requeue_running(db_session, again) == 1
    assert again.jobs[0][0] == "run_project_job"


async def test_erasing_the_user_drops_the_capability_and_stops_their_project(
    db_session, log, redis, found
):
    from app.users import service as users_service

    class _Saver:
        async def adelete_thread(self, thread_id: str) -> None:
            return None

    user = uuid.uuid4()
    project = await service.create(
        db_session, _Arq(), redis, user_id=user, goal=_goal(), request="x", capability="c"
    )

    await users_service.erase(db_session, _Saver(), user, redis)  # type: ignore[arg-type]

    assert await redis.get(f"agents:project-capability:{project.id}") is None
    assert await service.advance(db_session, log, redis, _Api(), FakeSourcing(), project) == "stop"


def _nothing_found(monkeypatch, dropped: dict[str, int]) -> None:
    async def search(db, log, project, capability, request):
        project.plan_id = uuid.uuid4()
        return []

    async def payload(db, *, user_id, plan_id, agent):
        return {"items": [], "dropped": dropped}

    monkeypatch.setattr(service, "_run_search", search)
    monkeypatch.setattr(service.runs_repository, "latest_payload", payload)


async def test_nothing_found_says_why_and_logs_the_counts(
    db_session, log, redis, monkeypatch, caplog
):
    counts = {"place": 8, "level": 12, "already_saved": 0}
    _nothing_found(monkeypatch, counts)
    user, api = uuid.uuid4(), _Api()
    api.context = lambda user_id: _context({"location": None}, [])  # type: ignore[method-assign]
    project = await service.create(
        db_session, _Arq(), redis, user_id=user, goal=_goal(), request="x", capability="c"
    )

    with caplog.at_level("INFO"):
        assert await service.advance(db_session, log, redis, api, FakeSourcing(), project) == "stop"

    assert (project.status, project.error_code) == ("failed", "nothing_found")
    assert project.note == (
        "20 results were found but none fit your place or your level. "
        "Add your location in your profile."
    )
    stopped = next(r for r in caplog.records if r.message == "project.stopped")
    assert stopped.extra_fields["dropped"] == counts  # counts only, no names
    assert stopped.extra_fields["error_code"] == "nothing_found"


async def test_no_new_companies_is_only_said_when_the_person_already_has_them(
    db_session, log, redis, monkeypatch
):
    _nothing_found(monkeypatch, {"already_saved": 5, "place": 1})
    user, api = uuid.uuid4(), _Api()
    api.context = lambda user_id: _context({"location": "Berlin, DE"}, [])  # type: ignore[method-assign]
    project = await service.create(
        db_session, _Arq(), redis, user_id=user, goal=_goal(), request="x", capability="c"
    )
    await service.advance(db_session, log, redis, api, FakeSourcing(), project)
    assert (project.note or "").startswith("No new companies fit this")


async def test_nothing_new_carries_on_with_the_goals_saved_matches(
    db_session, log, redis, monkeypatch
):
    _nothing_found(monkeypatch, {"already_saved": 6})
    user, api, goal = uuid.uuid4(), _Api(), _goal()
    saved = [{"domain": f"s{i}.example", "name": f"S{i}", "goal_id": goal["id"]} for i in range(5)]
    saved.insert(1, {"domain": "other.example", "name": "Other", "goal_id": str(uuid.uuid4())})
    api.context = lambda user_id: _context({}, saved)  # type: ignore[method-assign]
    project = await service.create(
        db_session, _Arq(), redis, user_id=user, goal=goal, request="x", capability="c"
    )

    assert await service.advance(db_session, log, redis, api, FakeSourcing(), project) == "next"

    assert (project.status, project.step) == ("running", "research")
    assert project.note == "Using the matches you already have."
    assert [c["domain"] for c in project.companies] == ["s0.example", "s1.example", "s2.example"]


async def test_nothing_found_at_all_is_not_blamed_on_the_person(
    db_session, log, redis, monkeypatch
):
    _nothing_found(monkeypatch, {})
    user, api = uuid.uuid4(), _Api()
    api.context = lambda user_id: _context({}, [])  # type: ignore[method-assign]
    project = await service.create(
        db_session, _Arq(), redis, user_id=user, goal=_goal(), request="x", capability="c"
    )
    await service.advance(db_session, log, redis, api, FakeSourcing(), project)
    assert project.note == "Nothing in our data matched this. Try wider words or another country."


async def _context(profile: dict, saved: list[dict]) -> dict:
    return {"profile": profile, "goals": [], "saved_companies": saved}


def test_the_note_names_the_places_the_person_left_out():
    note = service.nothing_note({"excluded_place": 4}, has_location=True)
    assert note == "4 results were found but none fit the places you left out."
