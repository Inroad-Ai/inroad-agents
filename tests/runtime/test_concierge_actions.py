"""Ask acts on the person's workspace: it finds the company, person, email or draft they
mean, shows one card made from the stored record, and changes it only once approved."""

from __future__ import annotations

import json
import uuid
from typing import Any
from unittest.mock import AsyncMock

import pytest

from app.agents.concierge.tools import TurnDeps, build_tools
from app.connectors.base import ConnectorUnavailable
from app.context.builder import ContextPack
from app.conversations.service import _carry_out, _system_prompt
from app.streaming.emitter import Emitter
from tests.runtime.fakes import FakeSourcing

ACME, BETA, ADA = str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4())
EMAIL, PRODUCT = str(uuid.uuid4()), str(uuid.uuid4())


def _workspace() -> dict[str, Any]:
    acme = {"id": ACME, "name": "Acme", "domain": "acme.example", "stage": "researched"}
    beta = {"id": BETA, "name": "Beta", "domain": "beta.example", "stage": "contacted"}
    draft = {"person_id": ADA, "person_name": "Ada Lin", "company": "Acme", "sequence_index": 1}
    return {
        "companies": [acme, beta],
        "companies_total": 2,
        "people": [{"id": ADA, "name": "Ada Lin", "org": "acme.example", "stage": "found"}],
        "people_total": 1,
        "customers": [{"product_id": PRODUCT, "name": "Bright Clinics"}],
        "today": [{"kind": "follow_up", "company_id": BETA, "name": "Beta", "reason": "No reply"}],
        "drafts": [{**draft, "subject": "Hello again", "body": "SECRET BODY"}],
        "scheduled": [{"id": EMAIL, "person_id": ADA, "person_name": "Ada Lin", "subject": "Hi"}],
        "do_not_contact": [],
    }


class _Api:
    def __init__(self) -> None:
        self.done: list[dict[str, Any]] = []
        self.saved: list[dict[str, Any]] = []
        self.sent: list[dict[str, Any]] = []
        self.drafts: list[Any] = []
        self.refuse: str | None = None
        self.searches: list[str] = []

    async def workspace(self, user_id: Any, goal_id: Any, search: str = "") -> dict[str, Any]:
        self.searches.append(search)
        found = _workspace()
        if search:
            rows = found["companies"]
            found["companies"] = [c for c in rows if search.lower() in c["domain"]]
        return found

    async def act(self, user_id: Any, goal_id: Any, action: dict[str, Any]) -> None:
        if self.refuse:
            raise ConnectorUnavailable("refused", status=409, code=self.refuse)
        self.done.append(action)

    async def save_matches(self, user_id: Any, goal_id: Any, matches: Any, run_id: Any) -> Any:
        self.saved += matches
        return [str(uuid.uuid4()) for _ in matches]

    async def save_person_draft(self, *args: Any) -> None:
        self.drafts.append(args)


class _Tools:
    def __init__(self) -> None:
        self.api, self.sourcing = _Api(), FakeSourcing()


class _Ask:
    """One turn: call a tool, read its card, answer the card."""

    def __init__(self, db: Any, redis: Any, log: Any, journey: str, **deps: Any) -> None:
        self.log, self.tools, self.user = log, _Tools(), uuid.uuid4()
        self.goal = str(uuid.uuid4())
        goal = {"id": self.goal, "journey": journey, "title": "My goal", "status": "active"}
        self.pack = ContextPack(
            user_id=self.user, profile={}, goals=[goal], saved_domains=frozenset()
        )
        self.stream = f"turn:{uuid.uuid4()}"
        turn = TurnDeps(
            user_id=self.user,
            db=db,
            redis=redis,
            tools=self.tools,  # type: ignore[arg-type]
            pack=self.pack,
            emitter=Emitter(log, self.stream),
            focus_goal_id=self.goal,
            **deps,
        )
        self.calls = {t.name: t for t in build_tools(turn)}
        self.redis = redis

    async def call(self, name: str, **args: Any) -> str:
        return str(await self.calls[name].ainvoke(args))

    async def cards(self) -> list[dict[str, Any]]:
        events = await self.log.read_after(self.stream, 0)
        return [e.block for e in events if e.type == "approval.required"]

    async def answer(self, approve: bool = True) -> str:
        from app.conversations import approvals

        (card,) = await self.cards()
        taken = await approvals.take(self.redis, user_id=self.user, approval_id=card["approvalId"])
        assert taken is not None
        return await _carry_out(
            None,
            None,
            None,  # type: ignore[arg-type]
            self.tools,
            self.user,
            taken["kind"],
            taken["payload"],
            approve,
        )


@pytest.fixture
def ask(db_session, redis, log):
    return lambda journey="job_seeker", **deps: _Ask(db_session, redis, log, journey, **deps)


async def test_the_workspace_is_read_without_message_text(ask):
    out = await ask().call("get_workspace", search="")

    assert ACME in out and "Hello again" in out and "SECRET BODY" not in out


async def test_moving_companies_shows_the_stored_names_and_waits(ask):
    a = ask()
    out = await a.call("propose_company_changes", company_ids=[ACME, BETA], stage="closed")

    (card,) = await a.cards()
    assert "Waiting for the person" in out and not a.tools.api.done
    assert card["title"] == "Move 2 companies to Closed"
    assert "Acme" in card["detail"] and "Beta" in card["detail"]

    assert "Acme" in await a.answer()
    assert a.tools.api.done == [
        {"do": "move_companies", "company_ids": [ACME, BETA], "stage": "closed"}
    ]


async def test_saying_no_changes_nothing(ask):
    a = ask()
    await a.call("propose_company_changes", company_ids=[ACME], stage="closed")

    assert "left that as it was" in await a.answer(approve=False)
    assert not a.tools.api.done


async def test_several_changes_to_one_company_are_one_card(ask):
    a = ask()
    await a.call(
        "propose_company_changes",
        company_ids=[BETA],
        rating="down",
        note="Too far away",
        today="snooze",
        snooze_days=5,
    )
    await a.answer()

    assert [x["do"] for x in a.tools.api.done] == ["rate_companies", "note_company", "today"]
    assert a.tools.api.done[2]["items"] == [{"kind": "follow_up", "company_id": BETA}]
    assert a.tools.api.done[2]["snooze_days"] == 5


async def test_an_id_that_is_not_in_the_workspace_makes_no_card(ask):
    a = ask()
    out = await a.call("propose_company_changes", company_ids=[str(uuid.uuid4())], stage="closed")

    assert "get_workspace" in out and not await a.cards()


async def test_nothing_to_change_makes_no_card(ask):
    a = ask()

    assert "Say what" in await a.call("propose_company_changes", company_ids=[ACME])
    assert "already" in await a.call(
        "propose_company_changes", company_ids=[BETA], stage="contacted"
    )
    assert "Today" in await a.call("propose_company_changes", company_ids=[ACME], today="done")
    assert not await a.cards()


async def test_a_person_moves_or_gets_an_outcome(ask):
    a = ask("general")
    await a.call("propose_people_changes", person_ids=[ADA], stage="replied")

    assert (await a.cards())[0]["title"] == "Move Ada Lin to Replied"
    await a.answer()
    assert a.tools.api.done == [{"do": "move_people", "person_ids": [ADA], "stage": "replied"}]


@pytest.mark.parametrize(
    ("journey", "name", "args"),
    [
        ("founder", "propose_company_changes", {"company_ids": [ACME], "stage": "closed"}),
        ("job_seeker", "propose_people_changes", {"person_ids": [ADA], "not_now": True}),
        ("job_seeker", "propose_leave_out_customers", {"names": ["Bright Clinics"]}),
        ("meet_people", "propose_save_companies", {"companies": [{"domain": "acme.example"}]}),
    ],
)
async def test_what_a_goal_does_not_have_is_said_not_failed(ask, journey, name, args):
    a = ask(journey)
    out = await a.call(name, **args)

    assert "goal" in out and not await a.cards() and not a.tools.api.done


async def test_a_founder_leaves_out_a_found_customer_by_name(ask):
    a = ask("founder")
    assert "get_workspace" in await a.call("propose_leave_out_customers", names=["Nobody"])
    await a.call("propose_leave_out_customers", names=["bright clinics"], reason="too_big")
    await a.answer()

    assert a.tools.api.done == [
        {
            "do": "leave_out_customers",
            "product_id": PRODUCT,
            "names": ["Bright Clinics"],
            "reason": "too_big",
            "undo": False,
        }
    ]


@pytest.mark.parametrize(("remove", "do"), [(False, "block"), (True, "unblock")])
async def test_do_not_contact_takes_an_address_or_a_domain(ask, remove, do):
    a = ask()
    await a.call("propose_do_not_contact", value="Jane@Acme.example", remove=remove)
    await a.answer()

    assert a.tools.api.done == [{"do": do, "kind": "email", "value": "jane@acme.example"}]


async def test_a_scheduled_email_is_cancelled(ask):
    a = ask()
    await a.call("propose_cancel_emails", email_ids=[EMAIL])

    assert "Ada Lin" in (await a.cards())[0]["detail"]
    await a.answer()
    assert a.tools.api.done == [{"do": "cancel_emails", "draft_ids": [EMAIL]}]


async def test_a_waiting_draft_is_shown_as_stored_and_not_rewritten_by_not_now(ask):
    a = ask()
    out = await a.call("propose_send_draft", person_id=ADA)

    events = await a.log.read_after(a.stream, 0)
    shown = [e.block for e in events if e.type == "block" and e.block["kind"] == "draft"]
    assert shown[0]["body"] == "SECRET BODY" and "SECRET BODY" not in out
    assert (await a.cards())[0]["action"] == "send_message"
    assert "Review" in await a.answer(approve=False)
    assert not a.tools.api.drafts and not a.tools.api.sent


async def test_companies_are_saved_to_the_goal_but_never_over_a_saved_one(ask):
    a = ask(said="Save new.example and acme.example")
    await a.call(
        "propose_save_companies",
        companies=[
            {"domain": "https://www.New.example/jobs", "role": "Engineer"},
            {"domain": "acme.example"},
        ],
    )
    card = (await a.cards())[0]
    assert "new.example" in card["detail"] and "Acme" not in card["detail"]
    await a.answer()

    assert [(m["domain"], m["matched_role_title"]) for m in a.tools.api.saved] == [
        ("new.example", "Engineer")
    ]


async def test_work_on_a_goal_can_carry_what_they_asked_for(ask, monkeypatch):
    started: list[dict[str, Any]] = []

    async def start(*args: Any, **kwargs: Any) -> uuid.UUID:
        started.append(kwargs)
        return uuid.uuid4()

    class _State:
        arq = None

    class _Emitter:
        async def emit(self, event: Any) -> None:
            return None

    monkeypatch.setattr("app.conversations.service.runs_service.start", start)
    a = ask("general")
    await a.call("propose_start_work", goal_id=a.goal, request="Design studios in Lisbon")
    card = (await a.cards())[0]
    payload = json.loads(await a.redis.get(f"agents:approval:{card['approvalId']}"))["payload"]
    kind = "start_plan"
    await _carry_out(None, _State(), _Emitter(), a.tools, a.user, kind, payload, True)  # type: ignore[arg-type]

    assert "Design studios in Lisbon" in card["detail"]
    assert started[0]["request"] == "Design studios in Lisbon"


async def test_a_refusal_after_approval_is_explained(ask):
    a = ask()
    await a.call("propose_cancel_emails", email_ids=[EMAIL])
    a.tools.api.refuse = "scheduled_email_not_found"

    assert "no longer waiting" in await a.answer()


async def test_this_is_the_page_they_have_open(ask):
    """An old company, far down a long list, is known because its page is open."""
    old = {"kind": "company", "id": str(uuid.uuid4()), "name": "Old Mill"}
    a = ask(viewing=old)
    await a.call("propose_company_changes", company_ids=[old["id"]], stage="closed")

    assert (await a.cards())[0]["title"] == "Move Old Mill to Closed"
    prompt = _system_prompt(a.pack, [], [], a.goal, old)
    assert "Old Mill" in prompt and old["id"] in prompt


async def test_a_name_that_fits_two_records_asks_which(ask):
    a = ask()
    out = json.loads(await a.call("get_workspace", search="example"))

    assert "Acme" in out["ask_first"] and "Beta" in out["ask_first"]
    assert "ask_first" not in json.loads(await a.call("get_workspace", search="acme"))


async def test_a_name_is_not_confused_with_a_match_elsewhere(ask):
    """Bo Reyes, not also Ada Lin, whose company's address has "bo" in it."""
    a = ask()
    people = [
        {"id": str(uuid.uuid4()), "name": "Ada Lin", "org": "acmerobotics.example"},
        {"id": str(uuid.uuid4()), "name": "Bo Reyes", "org": "betahealth.example"},
    ]
    a.tools.api.workspace = AsyncMock(
        return_value={**_workspace(), "companies": [], "people": people}
    )

    out = json.loads(await a.call("get_workspace", search="bo"))

    assert len(out["people"]) == 2
    assert "ask_first" not in out


async def test_a_company_is_saved_only_under_an_address_that_was_seen(ask):
    """Live, Ask saved a hospital under an address it remembered and had read nowhere."""
    a = ask(said="Save the York trust")
    a.tools.sourcing.company = AsyncMock(return_value=None)
    york = [{"domain": "yorkhospitals.example"}]

    refused = await a.call("propose_save_companies", companies=york)
    assert "web_search" in refused and not await a.cards()

    found = {"url": "https://careers.yorkhospitals.example/icu", "title": "ICU nurse"}
    a.tools.sourcing.web_search = AsyncMock(return_value={"results": [found]})
    await a.call("web_search", query="York hospital official site")
    await a.call("propose_save_companies", companies=york)

    assert "yorkhospitals.example" in (await a.cards())[0]["detail"]


async def test_part_of_an_address_that_was_seen_is_not_that_address(ask):
    a = ask(said="Save newyork.example.evil and york.example.evil")
    a.tools.sourcing.company = AsyncMock(return_value=None)

    await a.call("propose_save_companies", companies=[{"domain": "york.example"}])

    assert not await a.cards()


async def test_a_company_our_own_data_holds_can_be_saved(ask):
    a = ask()
    a.tools.sourcing.company = AsyncMock(return_value={"domain": "held.example"})

    await a.call("propose_save_companies", companies=[{"domain": "held.example"}])

    assert "held.example" in (await a.cards())[0]["detail"]


async def test_a_search_that_matches_nothing_shows_the_whole_goal(ask):
    """They say "the robotics one"; the saved name is Acme."""
    a = ask()
    everything = _workspace()
    nothing = {**everything, "companies": [], "people": [], "customers": []}
    a.tools.api.workspace = AsyncMock(side_effect=[nothing, everything])

    out = json.loads(await a.call("get_workspace", search="the robotics one"))

    assert [c["name"] for c in out["companies"]] == ["Acme", "Beta"]
    assert "Nothing is named" in out["search_note"] and "ask_first" not in out


async def test_a_card_for_one_company_says_its_address_not_its_name_twice(ask):
    a = ask()
    await a.call("propose_company_changes", company_ids=[ACME], stage="closed")

    card = (await a.cards())[0]
    assert (card["title"], card["detail"]) == ("Move Acme to Closed", "acme.example")
