"""A founder run handed to agents: the customer search, a buyer at the best
customers, their emails, then saving. Each mission starts its stage in
inroad-api and follows it; a failed buyer or email stage still lets the run
save what the search found, a failed search does not."""

from __future__ import annotations

import uuid
from typing import Any

from app.agents.founder_stages import agent as stages
from app.catalog.base import MissionContext
from app.journeys.playbooks import default_plan
from app.runs.service import outcome_of


class _Api:
    def __init__(self, outcomes: dict[str, dict[str, Any]]) -> None:
        self.outcomes = outcomes
        self.started: list[str] = []
        self.saved = False

    async def start_founder_stage(self, user_id, goal_id, run_id, stage):
        self.started.append(stage)

    async def founder_stage(self, user_id, goal_id, run_id, stage):
        return self.outcomes[stage]

    async def save_founder_result(self, user_id, goal_id, run_id):
        if self.outcomes["search"]["status"] != "done":
            raise RuntimeError("nothing kept")
        self.saved = True
        return {"customers": 12, "with_person": 5, "with_email": 3}


def _ctx(api: _Api, run_id: uuid.UUID | None = None) -> MissionContext:
    return MissionContext(
        user_id=uuid.uuid4(),
        goal={"id": str(uuid.uuid4()), "journey": "founder"},
        profile={},
        saved_domains=frozenset(),
        sourcing=None,  # type: ignore[arg-type]
        api=api,  # type: ignore[arg-type]
        run_id=run_id or uuid.uuid4(),
    )


DONE = {"status": "done", "counts": {"customers": 12, "with_person": 5, "with_email": 3}}


async def test_each_stage_is_started_followed_and_summed_up(monkeypatch):
    monkeypatch.setattr(stages, "POLL_SECONDS", 0)
    api = _Api({"search": DONE, "buyers": DONE, "emails": DONE})
    ctx = _ctx(api)

    search = await stages.CUSTOMER_SEARCH.run(ctx, stages.Brief(), [])
    buyers = await stages.BUYER_PICKER.run(ctx, stages.Brief(), [])
    emails = await stages.EMAIL_FINDER.run(ctx, stages.Brief(), [])
    saved = await stages.FOUNDER_SAVER.run(ctx, stages.Brief(), [])

    assert api.started == ["search", "buyers", "emails"] and api.saved
    assert search.summary == "12 possible customers found"
    assert buyers.summary == "a person to write to at 5" and emails.summary == "3 emails found"
    assert not any(r.failed for r in (search, buyers, emails, saved))


async def test_a_failed_buyer_stage_still_saves_but_a_failed_search_does_not(monkeypatch):
    monkeypatch.setattr(stages, "POLL_SECONDS", 0)
    failed = {"status": "failed", "error": "stage_failed"}
    ok = _Api({"search": DONE, "buyers": failed, "emails": DONE})
    buyers = await stages.BUYER_PICKER.run(_ctx(ok), stages.Brief(), [])
    assert not buyers.failed and "could not" in buyers.summary.lower()
    assert not (await stages.FOUNDER_SAVER.run(_ctx(ok), stages.Brief(), [])).failed

    broken = _Api({"search": failed, "buyers": failed, "emails": failed})
    assert (await stages.CUSTOMER_SEARCH.run(_ctx(broken), stages.Brief(), [])).failed
    saved = await stages.FOUNDER_SAVER.run(_ctx(broken), stages.Brief(), [])
    assert saved.failed
    assert outcome_of({"m1": buyers, "m4": saved}, {"m4"}) == ("failed", "save_failed")


def test_a_handed_off_founder_run_plans_the_pipeline_stages():
    goal = {"id": "g", "journey": "founder", "title": "Customers", "intent": {}}
    plan = default_plan(goal, {}, handed_off=True)
    assert [m.agent for m in plan.missions] == [
        "customer_search",
        "buyer_picker",
        "email_finder",
        "founder_saver",
        "outreach_handoff",
    ]
    assert plan.missions[3].after == ["m3"] and plan.missions[4].after == ["m4"]
    assert [m.agent for m in default_plan(goal, {}).missions][0] == "customer_scout"


def test_only_the_handed_off_founder_plan_may_use_the_founder_stages():
    import pytest

    from app.catalog.plan import InvalidPlan, MissionSpec, PlanSpec, validate_plan

    planned = PlanSpec(missions=[MissionSpec(id="m1", agent="customer_search", brief={})])
    with pytest.raises(InvalidPlan):
        validate_plan(planned)
    assert validate_plan(planned, allow_handoff_only=True) is planned
