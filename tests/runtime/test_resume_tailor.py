"""Resume Tailor: for one role, how the resume meets each requirement, with
evidence, and edits to the resume's own lines. An edit whose "before" is not
on the resume word for word is dropped: nothing is made up."""

from __future__ import annotations

import uuid
from typing import Any

from app.agents.resume_tailor import agent as tailor
from app.tailor import service

INPUT = {
    "company": {"name": "Acme", "what_it_does": "Rockets"},
    "role": {"title": "Platform Engineer", "skills": ["Go", "Postgres"]},
    "roles": ["Platform Engineer"],
    "resume": {
        "summary": "Backend engineer.",
        "skills": ["Python", "Postgres"],
        "work_history": [
            {
                "company": "Globex",
                "title": "Engineer",
                "description": "Rebuilt the ingest pipeline.",
            }
        ],
        "projects": [],
    },
}


def _tailoring() -> tailor.Tailoring:
    return tailor.Tailoring(
        requirements=[
            tailor.Requirement(req="Postgres", you="Strong", evidence="Skills list: Postgres"),
            tailor.Requirement(req="Go", you="Missing", evidence="Not on the resume"),
        ],
        changes=[
            tailor.Change(
                where="Globex",
                before="Rebuilt the ingest pipeline.",
                after="Rebuilt the Postgres ingest pipeline.",
            ),
            tailor.Change(where="Globex", before="Led a team of 40.", after="Led 40 engineers."),
        ],
    )


def test_an_edit_to_a_line_the_resume_does_not_have_is_dropped():
    kept = tailor.ground(_tailoring(), INPUT)
    assert [c.before for c in kept.changes] == ["Rebuilt the ingest pipeline."]
    assert len(kept.requirements) == 2


class _Api:
    async def tailor_input(self, user_id, goal_id, company_id, role):
        return INPUT


async def test_the_job_keeps_its_result_for_that_person_only(redis):
    user, job = uuid.uuid4(), uuid.uuid4().hex

    async def write(data: dict[str, Any]) -> tailor.Tailoring:
        return _tailoring()

    await service.queued(redis, job_id=job, user_id=user)
    await service.run(
        redis,
        _Api(),
        write,
        job_id=job,
        user_id=user,
        goal_id=uuid.uuid4(),
        company_id=uuid.uuid4(),
        role=None,
    )

    done = await service.read(redis, job_id=job, user_id=user)
    assert done["status"] == "done"
    assert done["result"]["role"] == "Platform Engineer"
    assert [c["after"] for c in done["result"]["changes"]] == [
        "Rebuilt the Postgres ingest pipeline."
    ]
    assert await service.read(redis, job_id=job, user_id=uuid.uuid4()) is None


async def test_tailoring_shows_each_step_as_it_happens(redis):
    user, job = uuid.uuid4(), uuid.uuid4().hex

    async def write(data: dict[str, Any]) -> tailor.Tailoring:
        return _tailoring()

    await service.queued(redis, job_id=job, user_id=user)
    await service.run(
        redis,
        _Api(),
        write,
        job_id=job,
        user_id=user,
        goal_id=uuid.uuid4(),
        company_id=uuid.uuid4(),
        role=None,
    )

    done = await service.read(redis, job_id=job, user_id=user)
    steps = done["steps"]
    assert [s["state"] for s in steps] == ["done"] * len(steps)
    assert steps[0]["detail"] == "Platform Engineer at Acme, 2 skills listed"
    assert steps[-1]["detail"] == "kept 1 of 2 edits: the other is not on your resume"
